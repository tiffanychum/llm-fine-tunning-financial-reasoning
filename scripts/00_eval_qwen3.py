"""
Qwen3-8B Evaluation — Baseline & Post-SFT/GRPO
===============================================

Evaluates any Qwen3-compatible model (base or fine-tuned) on sft_val_v1.jsonl.
Prompts are built with `apply_chat_template` + the Fino1 system prompt — the
same format used during SFT training, so baseline and SFT results are directly
comparable.

Supports both full models and LoRA / PEFT checkpoints.

Usage:

    # Full baseline on all 650 val examples (~1–2 h on Colab A100):
    python scripts/00_eval_qwen3.py --model Qwen/Qwen3-8B

    # Quick sanity check (50 examples, ~5 min):
    python scripts/00_eval_qwen3.py --model Qwen/Qwen3-8B --limit 50

    # Evaluate SFT checkpoint and compare against baseline:
    python scripts/00_eval_qwen3.py \\
        --model checkpoints/sft_qwen3/best \\
        --output results/sft_qwen3/scores.json \\
        --tag sft

    # Evaluate GRPO checkpoint:
    python scripts/00_eval_qwen3.py \\
        --model checkpoints/grpo_qwen3/best \\
        --output results/grpo_qwen3/scores.json \\
        --tag grpo

Outputs:
    <output_path>              — metrics JSON
    <output_dir>/samples.jsonl — per-example completions (context stripped)
    W&B run tagged with --tag
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import wandb
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from utils import score_completion

load_dotenv()

WANDB_PROJECT = "financial-reasoning-ft"
VAL_DATA_PATH = Path("data/processed/sft_val_v1.jsonl")

# Fino1 system prompt — identical to the one in 02_sft_qwen3.py.
# Using the exact same prompt for both training and eval is critical:
# any mismatch shifts the distribution and deflates eval accuracy.
SYSTEM_PROMPT = (
    "You are a financial analyst expert. "
    "You first think about the reasoning process as an internal monologue "
    "and then provide the user with the answer. "
    "Respond in the following format:\n"
    "<think>\n...\n</think>\n<answer>\n...\n</answer>"
)

# Default output when --tag baseline and no --output given
DEFAULT_BASELINE_OUTPUT = Path("results/baseline_qwen3/scores.json")


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def load_val_data(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Val data not found at {path}\n"
            "Run scripts/01_data_pipeline.py first (locally or on Colab)."
        )
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    if limit:
        examples = examples[:limit]
        print(f"  Limited to {limit} examples")
    print(f"  Loaded {len(examples)} val examples from {path}")
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# Model loading — handles both full models and LoRA / PEFT checkpoints
# ─────────────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(model_name: str, load_in_4bit: bool):
    """
    Load a tokenizer + model from a HuggingFace ID or local path.

    If the path contains adapter_config.json (LoRA checkpoint saved by
    SFTTrainer / TRL), the base model is loaded first and the adapter is
    merged so the result is a standard nn.Module for inference.
    """
    model_path = Path(model_name)
    is_peft = (model_path / "adapter_config.json").exists()

    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    if is_peft:
        # Read base model name from the adapter config
        with open(model_path / "adapter_config.json", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
        base_name = adapter_cfg.get("base_model_name_or_path", "Qwen/Qwen3-8B")
        print(f"  PEFT checkpoint detected — base: {base_name}")

        from peft import PeftModel

        base_model = AutoModelForCausalLM.from_pretrained(
            base_name,
            torch_dtype=torch.bfloat16 if not load_in_4bit else None,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, model_name)
        model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if not load_in_4bit else None,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

    tokenizer.padding_side = "left"
    model.eval()
    print(f"  Model on {next(model.parameters()).device}")
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Prompt building
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(tokenizer, example: dict) -> str:
    """
    Build an inference prompt using Qwen3's chat template.

    enable_thinking=True prepends <think>\\n to the assistant turn, activating
    Qwen3's native chain-of-thought mode.  Falls back gracefully for older
    tokenizer versions that don't accept the parameter.
    """
    context  = example.get("context", "")
    question = example.get("question", "")

    user_content = (
        f"Financial Context:\n{context[:3000]}\n\nQuestion: {question}"
        if context else
        f"Question: {question}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(
    model,
    tokenizer,
    examples: list[dict],
    batch_size: int = 2,
    max_new_tokens: int = 1024,
) -> list[dict]:
    results = []

    for i in tqdm(range(0, len(examples), batch_size), desc="Evaluating"):
        batch   = examples[i : i + batch_size]
        prompts = [build_prompt(tokenizer, ex) for ex in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j, (ex, output) in enumerate(zip(batch, outputs)):
            prompt_len = inputs["input_ids"][j].shape[0]
            completion = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            scored     = score_completion(completion, ex["answer"])
            results.append({**ex, "completion": completion, **scored})

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Metrics & reporting
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {}
    return {
        "n":                 n,
        "accuracy":          sum(1 for r in results if r["correct"]) / n,
        "format_think_pct":  sum(1 for r in results if r["has_think"]) / n,
        "format_answer_pct": sum(1 for r in results if r["has_answer"]) / n,
        "mean_score":        sum(r["score"] for r in results) / n,
    }


def print_report(
    metrics: dict,
    model_name: str,
    results: list[dict],
    baseline_acc: float | None = None,
) -> None:
    width = 60
    print(f"\n{'='*width}")
    print(f"  EVAL — {model_name}")
    print(f"{'='*width}")
    print(f"  Examples evaluated : {metrics['n']}")
    print(f"  Accuracy           : {metrics['accuracy']:.1%}")
    if baseline_acc is not None:
        delta = (metrics["accuracy"] - baseline_acc) * 100
        print(f"  vs Qwen3-8B base   : {delta:+.1f} pp  (baseline {baseline_acc:.1%})")
    print(f"  Mean score         : {metrics['mean_score']:.3f}")
    print(f"  Has <think> tag    : {metrics['format_think_pct']:.1%}")
    print(f"  Has <answer> tag   : {metrics['format_answer_pct']:.1%}")
    print(f"{'='*width}")

    failures = [r for r in results if not r["correct"]][:3]
    if failures:
        print("\n  Sample failures:")
        for r in failures:
            print(f"\n  Q: {r['question'][:80]}")
            print(f"  Expected  : {r['answer']}")
            print(f"  Predicted : {r.get('predicted', 'N/A')}")
            print(f"  Has think : {r['has_think']}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(
    model_name: str,
    output: str | None,
    limit: int | None,
    batch_size: int,
    max_new_tokens: int,
    tag: str,
    load_in_4bit: bool,
) -> dict:
    output_path  = Path(output) if output else DEFAULT_BASELINE_OUTPUT
    samples_path = output_path.parent / "samples.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    wandb.init(
        project=WANDB_PROJECT,
        name=f"eval-{tag}-{Path(model_name).name}",
        tags=["eval", tag, "qwen3"],
        config={
            "model":      model_name,
            "limit":      limit,
            "eval_data":  str(VAL_DATA_PATH),
            "tag":        tag,
            "load_in_4bit": load_in_4bit,
        },
    )

    examples = load_val_data(VAL_DATA_PATH, limit=limit)

    print(f"\n[Model] Loading {model_name}  (4-bit={load_in_4bit})...")
    model, tokenizer = load_model_and_tokenizer(model_name, load_in_4bit)

    print(f"\n[Eval] Running inference  batch_size={batch_size}  max_new_tokens={max_new_tokens}")
    results = run_inference(model, tokenizer, examples, batch_size=batch_size, max_new_tokens=max_new_tokens)

    metrics = compute_metrics(results)

    # Load Qwen3-8B baseline for delta reporting when evaluating SFT / GRPO
    baseline_acc = None
    if tag != "baseline" and DEFAULT_BASELINE_OUTPUT.exists():
        try:
            with open(DEFAULT_BASELINE_OUTPUT, encoding="utf-8") as f:
                baseline_acc = json.load(f)["metrics"]["accuracy"]
        except (OSError, KeyError, json.JSONDecodeError):
            pass

    print_report(metrics, model_name, results, baseline_acc=baseline_acc)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model": model_name, "eval_data": str(VAL_DATA_PATH), "tag": tag, "metrics": metrics},
            f,
            indent=2,
        )

    with open(samples_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({k: v for k, v in r.items() if k != "context"}) + "\n")

    wandb.log({f"{tag}/{k}": v for k, v in metrics.items()})
    wandb.summary[f"{tag}/accuracy"] = metrics["accuracy"]

    print(f"\n✅ Results → {output_path}")
    wandb.finish()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a Qwen3-compatible model on the FinCoT val set."
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen3-8B",
        help="HuggingFace model ID or local checkpoint path  (default: Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path  (default: results/baseline_qwen3/scores.json)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of val examples for a quick check",
    )
    parser.add_argument(
        "--batch_size", type=int, default=2,
        help="Inference batch size  (default: 2; reduce to 1 if OOM)",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=1024,
        help="Max tokens to generate per example  (default: 1024)",
    )
    parser.add_argument(
        "--tag", default="baseline",
        choices=["baseline", "sft", "grpo"],
        help="Eval phase tag for W&B logging  (default: baseline)",
    )
    parser.add_argument(
        "--no_4bit", action="store_true",
        help="Disable 4-bit quantization and load in bf16 (needs more VRAM)",
    )
    args = parser.parse_args()

    main(
        model_name    = args.model,
        output        = args.output,
        limit         = args.limit,
        batch_size    = args.batch_size,
        max_new_tokens= args.max_new_tokens,
        tag           = args.tag,
        load_in_4bit  = not args.no_4bit,
    )

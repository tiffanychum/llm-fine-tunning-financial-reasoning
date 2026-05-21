"""
Qwen3-8B Local Baseline via OpenRouter  (no GPU required)
=========================================================

Calls qwen/qwen3-8b via the OpenRouter API to evaluate on the same
sft_val_v1.jsonl test set used for SFT training.  Results are saved to
results/baseline_qwen3/ and are directly comparable to the SFT model
evaluated on Colab with scripts/00_eval_qwen3.py.

Usage:
    # Set your key first (one-time):
    export OPENROUTER_API_KEY=sk-or-...

    # Full 650-example baseline (~30-60 min at 5 concurrent):
    python scripts/00_eval_qwen3_local.py

    # Quick sanity check (10 examples):
    python scripts/00_eval_qwen3_local.py --limit 10

    # Resume if interrupted (already-completed questions are skipped):
    python scripts/00_eval_qwen3_local.py

Output:
    results/baseline_qwen3/scores.json      — metrics
    results/baseline_qwen3/samples.jsonl    — per-example completions
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as async_tqdm

sys.path.insert(0, str(Path(__file__).parent))
from utils import score_completion

load_dotenv()

VAL_DATA_PATH    = Path("data/processed/sft_val_v1.jsonl")
RESULTS_DIR      = Path("results/baseline_qwen3")
SAMPLES_PATH     = RESULTS_DIR / "samples.jsonl"
SCORES_PATH      = RESULTS_DIR / "scores.json"

OPENROUTER_BASE  = "https://openrouter.ai/api/v1"
# Qwen3-8B on OpenRouter  (instruct variant follows the system prompt better)
DEFAULT_MODEL    = "qwen/qwen3-8b"

# Fino1 system prompt — identical to 02_sft_qwen3.py and 00_eval_qwen3.py.
# Must match training exactly so baseline and SFT scores are on the same distribution.
SYSTEM_PROMPT = (
    "You are a financial analyst expert. "
    "You first think about the reasoning process as an internal monologue "
    "and then provide the user with the answer. "
    "Respond in the following format:\n"
    "<think>\n...\n</think>\n<answer>\n...\n</answer>"
)


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def load_val_data(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Val data not found at {path}\n"
            "Run:  WANDB_MODE=disabled python scripts/01_data_pipeline.py"
        )
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    if limit:
        examples = examples[:limit]
        print(f"  Limited to {limit} examples")
    print(f"  Loaded {len(examples)} val examples from {path}")
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# API call
# ─────────────────────────────────────────────────────────────────────────────

async def call_qwen3(
    example: dict,
    client: AsyncOpenAI,
    model: str,
) -> str:
    """Call Qwen3-8B via OpenRouter (OpenAI-compatible)."""
    context  = example.get("context", "")
    question = example.get("question", "")

    user_content = (
        f"Financial Context:\n{context[:3000]}\n\nQuestion: {question}"
        if context else
        f"Question: {question}"
    )
    # Append strict format reminder — the pre-SFT model needs explicit instruction
    # to output a bare number in <answer> (the SFT model learns this from training data).
    user_content += (
        "\n\nIMPORTANT: After </think>, write ONLY the numeric result "
        "(digits only, no words, no units, no % sign) inside <answer>...</answer>. "
        "Example: <answer>42.5</answer>"
    )

    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": user_content},
                # Prefill the assistant turn with <think> to activate Qwen3's
                # native chain-of-thought mode — equivalent to enable_thinking=True
                # in the local HuggingFace tokenizer.
                {"role": "assistant", "content": "<think>\n"},
            ],
            temperature=0.1,
            max_tokens=2000,
        )
        # The API continues from our prefill, so we prepend <think> back
        body = resp.choices[0].message.content or ""
        return "<think>\n" + body
    except Exception as e:  # pylint: disable=broad-except
        print(f"\n  API error: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation runner  (resume-safe: already-scored questions are skipped)
# ─────────────────────────────────────────────────────────────────────────────

async def run_eval(
    examples: list[dict],
    client: AsyncOpenAI,
    model: str,
    max_concurrent: int,
) -> list[dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load already-completed questions to support resume
    done_questions: set[str] = set()
    cached_results: list[dict] = []
    if SAMPLES_PATH.exists():
        with open(SAMPLES_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done_questions.add(r["question"])
                cached_results.append(r)
        if done_questions:
            print(f"  Resuming — {len(done_questions)} already evaluated, "
                  f"{len(examples) - len(done_questions)} remaining")

    to_run = [ex for ex in examples if ex["question"] not in done_questions]
    print(f"  Calling {model} for {len(to_run)} examples "
          f"(concurrency={max_concurrent})...")

    semaphore = asyncio.Semaphore(max_concurrent)

    async def eval_one(ex: dict) -> dict:
        async with semaphore:
            completion = await call_qwen3(ex, client, model)
            scored     = score_completion(completion, ex["answer"])
            result     = {**ex, "completion": completion, **scored}
            # Append immediately so partial results survive interruption
            with open(SAMPLES_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in result.items()
                                    if k != "context"}) + "\n")
            return result

    tasks = [eval_one(ex) for ex in to_run]
    new_results: list[dict] = []
    for coro in async_tqdm(asyncio.as_completed(tasks), total=len(tasks),
                           desc="Evaluating"):
        new_results.append(await coro)

    return cached_results + new_results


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


def print_report(metrics: dict, model: str, results: list[dict]) -> None:
    width = 60
    print(f"\n{'='*width}")
    print(f"  QWEN3-8B BASELINE  — {model}")
    print(f"{'='*width}")
    print(f"  Examples evaluated : {metrics['n']}")
    print(f"  Accuracy           : {metrics['accuracy']:.1%}  ← beat this after SFT")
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

async def main(model: str, limit: int | None, max_concurrent: int) -> dict:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        print("❌  OPENROUTER_API_KEY not set.")
        print("    Export it first:  export OPENROUTER_API_KEY=sk-or-...")
        sys.exit(1)

    client = AsyncOpenAI(base_url=OPENROUTER_BASE, api_key=api_key)

    examples = load_val_data(VAL_DATA_PATH, limit=limit)

    results = await run_eval(examples, client, model, max_concurrent)

    metrics = compute_metrics(results)
    print_report(metrics, model, results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCORES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"model": model, "eval_data": str(VAL_DATA_PATH),
             "tag": "baseline", "metrics": metrics},
            f, indent=2,
        )

    print(f"\n✅ Scores  → {SCORES_PATH}")
    print(f"   Samples → {SAMPLES_PATH}")
    print("\n   Upload results/baseline_qwen3/ to Colab to compare with SFT.")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3-8B on FinCoT val set via OpenRouter (no GPU needed)."
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"OpenRouter model slug  (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit to N examples for a quick sanity check",
    )
    parser.add_argument(
        "--concurrent", type=int, default=5,
        help="Max concurrent API calls  (default: 5)",
    )
    args = parser.parse_args()
    asyncio.run(main(model=args.model, limit=args.limit, max_concurrent=args.concurrent))

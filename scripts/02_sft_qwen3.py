"""
SFT Training — Qwen3-8B on FinCoT, after Fin-o1 (arXiv:2502.08127)
==================================================================

Like the paper: Qwen3-8B, FinCoT reasoning traces, 3 epochs, SFT before GRPO.
Unlike the paper: 4-bit QLoRA on one GPU, learning rate 2e-5 (the paper reports 5e-6),
a 4096-token limit, and a numeric <answer> tag instead of a written answer.
See the README for the full comparison.

How the loss works: the chat template is applied to the whole conversation, then
train_on_responses_only() masks the system and user parts. Only the reasoning and the
answer are trained on. Without it, most of the loss is on copying financial tables.

Usage:
    python scripts/02_sft_qwen3.py --config config/sft_qwen3_v2.yaml
    python scripts/02_sft_qwen3.py --config config/sft_qwen3_v2.yaml --resume

Outputs:
    checkpoints/sft_qwen3_v2/final/   — the adapter after the last step
"""

import unsloth  # must be first — patches trl/transformers/peft at import time

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import torch
import wandb
import yaml
from datasets import Dataset
from dotenv import load_dotenv
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

sys.path.insert(0, str(Path(__file__).parent))
from utils import build_messages, latest_checkpoint

load_dotenv()

# Google Drive backup path (Colab only — ignored locally if Drive not mounted)
# Same folder as the notebook ("Colab Notebooks", with an s).
DRIVE_CHECKPOINTS = Path("/content/drive/MyDrive/Colab Notebooks/checkpoints")

# ─────────────────────────────────────────────────────────────────
# Drive backup callback (same as Project 1 — keeps checkpoints safe)
# ─────────────────────────────────────────────────────────────────

class DriveBackupCallback(TrainerCallback):
    """Copy each checkpoint to Google Drive immediately after it's saved."""

    def __init__(self, drive_dir: Path):
        self.drive_dir = drive_dir

    def on_save(self, args, state, control, **kwargs):
        src = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        dst = self.drive_dir / f"checkpoint-{state.global_step}"
        if src.exists() and Path("/content/drive").exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"\n  💾 Checkpoint backed up to Drive: {dst}")
        return control


# ─────────────────────────────────────────────────────────────────
# Data formatting
# ─────────────────────────────────────────────────────────────────

def format_example(example: dict) -> dict | None:
    """
    Convert a FinCoT example to Fino1-style conversational format.

    The assistant response is formatted as:
        <think>
        {step-by-step reasoning}
        </think>
        <answer>{numeric answer}</answer>

    This matches Qwen3's native thinking output format AND our eval metric.
    """
    if "completion" in example:        # the model's own answer, kept word for word
        return {"messages": build_messages(example)
                            + [{"role": "assistant", "content": example["completion"]}]}

    trace = example.get("reasoning_trace", "")

    think_match  = re.search(r"<think>(.*?)</think>",   trace, re.DOTALL)
    answer_match = re.search(r"<answer>(.*?)</answer>", trace, re.DOTALL)

    if not think_match or not answer_match:
        return None

    thinking = think_match.group(1).strip()
    answer   = answer_match.group(1).strip()

    # Reconstruct in Qwen3-native thinking format
    assistant_content = f"<think>\n{thinking}\n</think>\n<answer>{answer}</answer>"

    return {
        "messages": build_messages(example)
                    + [{"role": "assistant", "content": assistant_content}]
    }


def load_and_format(path: str, tokenizer, max_tokens: int) -> Dataset:
    with open(path) as f:
        raw = [json.loads(l) for l in f]
    formatted = [format_example(ex) for ex in raw]
    formatted = [ex for ex in formatted if ex is not None]
    print(f"  Formatted: {len(formatted)} / {len(raw)} examples "
          f"({len(formatted)/len(raw):.0%} passed format check)")

    # An example over the limit would lose its end, which is the answer. Drop it.
    texts = [tokenizer.apply_chat_template(ex["messages"], tokenize=False) for ex in formatted]
    rows  = [{"text": t} for t in texts
             if len(tokenizer(t, add_special_tokens=False)["input_ids"]) <= max_tokens]
    print(f"  Fit in {max_tokens} tokens: {len(rows)} / {len(texts)}")
    return Dataset.from_list(rows)


def check_loss_mask(trainer, tokenizer) -> None:
    """Stop before a long run if the loss covers the prompt, or misses the answer."""
    row     = trainer.train_dataset[0]
    trained = [tok for tok, label in zip(row["input_ids"], row["labels"]) if label != -100]
    text    = tokenizer.decode(trained)
    if "Financial Context:" in text or "</answer>" not in text:
        raise RuntimeError(f"Loss mask is wrong. Trained text starts with: {text[:200]!r}")
    print(f"  Loss mask OK: training on {len(trained)} of {len(row['input_ids'])} tokens "
          "in the first example")


# ─────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────

def main(config_path: str, resume: bool = False):
    cfg = yaml.safe_load(open(config_path))

    wandb.init(
        project="financial-reasoning-ft",
        name=cfg["experiment"]["name"],
        tags=cfg["experiment"]["tags"],
        config=cfg,
    )

    # ── Model loading ────────────────────────────────────────────
    # Qwen3-8B is loaded in 4-bit (NF4) to fit 4096 context on A100 40 GB.
    # Unlike the Qwen2.5 run (which used bf16 full precision at seq_len=2048),
    # 4-bit lets us restore the full 4096 context without OOM.
    print(f"\n[Setup] Loading {cfg['model']['name']}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        dtype=None,  # auto — 4-bit NF4 base + bf16 compute on A100
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    model.print_trainable_parameters()

    # No eos_token workaround needed for Qwen3 — its tokenizer already has
    # eos_token = "<|im_end|>" set correctly (verified from HF model page).
    # This was the main source of bugs in the Qwen2.5 training run.

    # ── Data ────────────────────────────────────────────────────
    print("\n[Data] Loading and formatting datasets...")
    train_ds = load_and_format(
        cfg["data"]["train_path"], tokenizer, cfg["model"]["max_seq_length"])

    # ── Trainer ─────────────────────────────────────────────────
    t = cfg["training"]
    checkpoint_dir = cfg["output"]["checkpoint_dir"]

    # Named after the run, so v2 can never resume from a v1 checkpoint.
    drive_dir = DRIVE_CHECKPOINTS / Path(checkpoint_dir).name

    steps_per_epoch = math.ceil(
        len(train_ds) / (t["per_device_batch_size"] * t["gradient_accumulation_steps"]))
    warmup_steps = round(t["warmup_ratio"] * steps_per_epoch * t["epochs"])

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        callbacks=[DriveBackupCallback(drive_dir)],
        args=SFTConfig(
            dataset_text_field="text",         # chat template already applied
            packing=t["packing"],
            max_length=cfg["model"]["max_seq_length"],

            # ── Training hyperparameters ──────────────────────────
            num_train_epochs=t["epochs"],
            learning_rate=t["learning_rate"],
            per_device_train_batch_size=t["per_device_batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            warmup_steps=warmup_steps,         # newer transformers has no warmup_ratio
            lr_scheduler_type=t["scheduler"],
            fp16=t["fp16"],
            bf16=t["bf16"],
            max_grad_norm=t["max_grad_norm"],

            # ── Checkpoint / eval ─────────────────────────────────
            # eval_strategy="no" disables in-training eval (OOMs at seq=4096 without FA2)
            # Run 00_eval_qwen3.py after training instead.
            eval_strategy="no",
            save_strategy=t.get("save_strategy", "steps"),
            save_steps=t.get("save_steps", 500),
            save_total_limit=t["save_total_limit"],
            logging_steps=t["logging_steps"],
            output_dir=checkpoint_dir,
            report_to="wandb",
        ),
    )

    # ── Loss on the assistant part only ─────────────────────────
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    check_loss_mask(trainer, tokenizer)

    # ── Resume ───────────────────────────────────────────────────
    resume_ckpt = None
    if resume:
        found = latest_checkpoint(checkpoint_dir, drive_dir)
        if found is None:
            print("\n[Resume] No checkpoint found — starting from scratch")
        else:
            local = Path(checkpoint_dir) / found.name
            if found != local:
                shutil.copytree(found, local, dirs_exist_ok=True)
            resume_ckpt = str(local)
            print(f"\n[Resume] Resuming from {found}")

    # ── Train ────────────────────────────────────────────────────
    print("\n[Train] Starting SFT...")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = Path(checkpoint_dir) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    if Path("/content/drive").exists():
        shutil.copytree(final_dir, drive_dir / "final", dirs_exist_ok=True)
    print(f"\n✅ SFT model saved to {final_dir}")
    print(f"  Next: python scripts/00_eval_qwen3.py --model {final_dir} "
          "--output results/sft_qwen3_v2/scores.json --tag sft")

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sft_qwen3_v2.yaml")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint (local or Drive)")
    args = parser.parse_args()
    main(args.config, resume=args.resume)

"""
GRPO Training
Teaches the model to get answers CORRECT through trial and error (8 attempts per question).
Always starts from the SFT checkpoint.

Usage:
    python scripts/03_grpo_train.py --test-rewards            # no GPU needed
    python scripts/03_grpo_train.py --config config/grpo_v2.yaml

Outputs:
    checkpoints/grpo_qwen3_v2/final/    — the adapter after the last step

Score it with scripts/00_eval_qwen3.py, the same script used for the baseline and SFT.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import answers_match, build_messages, extract_answer_from_tags, read_answer

REWARD_DEFAULTS = {
    "format_weight": 0.2,
    "accuracy_weight": 0.8,
    "tolerance_exact": 0.01,
    "tolerance_close": 0.05,
    "tolerance_partial": 0.15,
}


# ─────────────────────────────────────────────────────────────────
# Rewards — tested before any training
# ─────────────────────────────────────────────────────────────────

def format_reward(completion: str) -> float:
    """1.0 for <think> and <answer>, 0.3 for <answer> only, otherwise 0."""
    has_think  = bool(re.search(r"<think>.*?</think>", completion, re.DOTALL))
    has_answer = bool(re.search(r"<answer>.+?</answer>", completion, re.DOTALL))
    if has_think and has_answer:
        return 1.0
    return 0.3 if has_answer else 0.0


def accuracy_reward(completion: str, truth: str, cfg: dict) -> float:
    """Graded by relative error. Reads numbers exactly as the evaluation does."""
    answer = extract_answer_from_tags(completion)
    for tolerance, reward in (("tolerance_exact", 1.0), ("tolerance_close", 0.5),
                              ("tolerance_partial", 0.2)):
        if answers_match(read_answer(answer, truth, cfg[tolerance]), truth, cfg[tolerance]):
            return reward
    return 0.0


def make_reward(cfg: dict | None = None):
    """The reward function for GRPOTrainer, which passes the `answer` column as a list."""
    cfg = {**REWARD_DEFAULTS, **(cfg or {})}

    def combined_reward(completions: list, answer: list, **kwargs) -> list:
        return [
            cfg["format_weight"] * format_reward(c)
            + cfg["accuracy_weight"] * accuracy_reward(c, a, cfg)
            for c, a in zip(completions, answer)
        ]

    return combined_reward


def run_reward_tests() -> bool:
    """Must pass 100% before GRPO training begins."""
    test_cases = [
        ("<think>calc</think><answer>17.14%</answer>", "17.14", 1.0),
        ("<think>calc</think><answer>17.14</answer>",  "17.14", 1.0),
        ("<think>calc</think><answer>17.50%</answer>", "17.14", 0.6),   # 2.1% off
        ("<think>calc</think><answer>99</answer>",     "17.14", 0.2),   # format only
        ("<answer>17.14</answer>",                     "17.14", 0.86),  # no <think>
        ("no tags, 17.14",                             "17.14", 0.0),
        ("",                                           "17.14", 0.0),
    ]
    reward = make_reward()
    all_pass = True
    print("\n[Reward Tests]")
    for completion, truth, expected in test_cases:
        actual = reward([completion], [truth])[0]
        ok = abs(actual - expected) < 1e-6
        print(f"  {'✅' if ok else '❌'} expected {expected:.2f} got {actual:.2f}  |  {completion[:45]!r}")
        all_pass = all_pass and ok
    return all_pass


# ─────────────────────────────────────────────────────────────────
# RL dataset
# ─────────────────────────────────────────────────────────────────

def build_prompt(tokenizer, example: dict) -> str:
    """Same prompt as SFT and evaluation."""
    return tokenizer.apply_chat_template(
        build_messages(example), tokenize=False, add_generation_prompt=True, enable_thinking=True)


def filter_solvable(examples, model, tokenizer, max_new_tokens: int, n_attempts: int = 8) -> list[dict]:
    """
    Keep only questions the SFT model gets right in at least 1 of 8 attempts.
    GRPO cannot learn from a question where every attempt gets the same reward.
    """
    import torch
    from tqdm import tqdm

    cfg, solvable = REWARD_DEFAULTS, []
    print(f"\n[RL Filter] Testing {len(examples)} questions ({n_attempts} attempts each)...")
    for example in tqdm(examples):
        inputs = tokenizer(build_prompt(tokenizer, example), return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                do_sample=True,
                num_return_sequences=n_attempts,
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if any(accuracy_reward(t, example["answer"], cfg) == 1.0 for t in texts):
            solvable.append(example)
    print(f"  Solvable: {len(solvable)} / {len(examples)}")
    return solvable


# ─────────────────────────────────────────────────────────────────
# GRPO training
# ─────────────────────────────────────────────────────────────────

def main(config_path: str) -> None:
    assert run_reward_tests(), "❌ Reward function tests failed — fix before training."
    print("✅ All reward tests passed.")

    from unsloth import FastLanguageModel  # must be first — patches trl/transformers/peft
    import wandb
    import yaml
    from datasets import Dataset
    from dotenv import load_dotenv
    from trl import GRPOConfig, GRPOTrainer

    load_dotenv()
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    wandb.init(project="financial-reasoning-ft", name=cfg["experiment"]["name"],
               tags=cfg["experiment"]["tags"], config=cfg)

    # The SFT checkpoint already holds the LoRA adapter, and GRPO keeps training it.
    print(f"\n[Setup] Loading SFT checkpoint: {cfg['model']['sft_checkpoint']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["sft_checkpoint"],
        max_seq_length=cfg["model"]["max_seq_length"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        target_modules=cfg["lora"]["target_modules"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    t = cfg["training"]
    # In the run's own folder, so a new SFT checkpoint never reuses an old filter result.
    checkpoint_dir = Path(cfg["output"]["checkpoint_dir"])
    solvable_path  = checkpoint_dir / "rl_solvable.jsonl"
    if solvable_path.exists():
        with open(solvable_path, encoding="utf-8") as f:
            solvable = [json.loads(line) for line in f]
        print(f"\n[RL Filter] Loaded {len(solvable)} solvable questions from {solvable_path}")
    else:
        with open(cfg["data"]["rl_path"], encoding="utf-8") as f:
            questions = [json.loads(line) for line in f]
        # Prompt and completion must fit together
        room = cfg["model"]["max_seq_length"] - t["max_completion_length"]
        questions = [q for q in questions if len(tokenizer(build_prompt(tokenizer, q))["input_ids"]) <= room]
        FastLanguageModel.for_inference(model)
        solvable = filter_solvable(questions, model, tokenizer, t["max_completion_length"])
        FastLanguageModel.for_training(model)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with open(solvable_path, "w", encoding="utf-8") as f:
            for example in solvable:
                f.write(json.dumps(example) + "\n")

    dataset = Dataset.from_list([
        {"prompt": build_prompt(tokenizer, ex), "answer": str(ex["answer"])} for ex in solvable])

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_reward(cfg["reward"])],
        train_dataset=dataset,
        args=GRPOConfig(
            num_train_epochs=t["epochs"],
            learning_rate=t["learning_rate"],
            per_device_train_batch_size=t["per_device_batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            num_generations=t["num_generations"],
            max_completion_length=t["max_completion_length"],
            temperature=t["temperature"],
            beta=t["kl_coef"],
            bf16=True,
            save_steps=t["save_steps"],
            save_total_limit=t["save_total_limit"],
            logging_steps=t["logging_steps"],
            output_dir=str(checkpoint_dir),
            report_to="wandb",
        ),
    )

    print("\n[Train] Starting GRPO...")
    trainer.train()

    final_dir = checkpoint_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\n✅ GRPO model saved to {final_dir}")
    print(f"  Next: python scripts/00_eval_qwen3.py --model {final_dir} "
          "--output results/grpo_qwen3_v2/scores.json --tag grpo")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/grpo_v2.yaml")
    parser.add_argument("--test-rewards", action="store_true", help="Run the reward tests and stop")
    args = parser.parse_args()
    if args.test_rewards:
        sys.exit(0 if run_reward_tests() else 1)
    main(args.config)

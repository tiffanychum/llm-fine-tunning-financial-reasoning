"""
GRPO Training
Teaches the model to get answers CORRECT through trial and error (8 attempts per question).
Starts from the base Qwen3-8B, because SFT did not beat it (see the README).

Usage:
    python scripts/03_grpo_train.py --test-rewards            # no GPU needed
    python scripts/04_generate.py --probe --data <questions> --out probe.jsonl
    python scripts/03_grpo_train.py --probe probe.jsonl --max_steps 3     # speed test
    python scripts/03_grpo_train.py --probe probe.jsonl [--resume]

Outputs:
    checkpoints/grpo_qwen3_v3/checkpoint-N/   — copied to Drive when saved
    checkpoints/grpo_qwen3_v3/log.jsonl       — reward, answer length and time per step

Choose the checkpoint on the validation questions with 04_generate.py and 06_compare.py.
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import answers_match, build_messages, extract_answer_from_tags, latest_checkpoint, read_answer

DRIVE_CHECKPOINTS = Path("/content/drive/MyDrive/Colab Notebooks/checkpoints")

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


def learnable(probe: list[dict], max_prompt_tokens: int) -> list[str]:
    """
    Ids of the questions that the model gets right in some attempts and wrong in others.

    GRPO learns from the difference between attempts. A question that is always right, or
    never right (often a bad label), gives every attempt the same reward and teaches nothing.
    """
    results, tokens = defaultdict(list), {}
    for r in probe:
        results[r["id"]].append(r["correct"])
        tokens[r["id"]] = r["prompt_tokens"]
    return sorted(i for i, c in results.items()
                  if any(c) and not all(c) and tokens[i] <= max_prompt_tokens)


# ─────────────────────────────────────────────────────────────────
# GRPO training
# ─────────────────────────────────────────────────────────────────

def make_callback(base_class, folder: Path, max_minutes: float | None):
    """Logs each step, copies checkpoints to Drive, and stops in time to save the last one."""
    class Progress(base_class):
        def __init__(self):
            self.start = self.last = None

        def on_step_begin(self, args, state, control, **kwargs):
            self.start = self.start or time.time()
            self.last = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            self.seconds, minutes = now - self.last, (now - self.start) / 60
            left = (state.max_steps - state.global_step) * self.seconds / 60
            print(f"[step {state.global_step}/{state.max_steps}] {self.seconds:.0f}s, "
                  f"{minutes:.0f} min so far, about {left:.0f} min left", flush=True)
            if max_minutes and minutes + self.seconds / 60 > max_minutes:
                print(f"Time limit of {max_minutes} min reached: saving and stopping", flush=True)
                control.should_save = control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            row = {"step": state.global_step, "seconds": round(getattr(self, "seconds", 0), 1),
                   **{k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))}}
            with open(folder / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if DRIVE_CHECKPOINTS.parent.exists():
                (DRIVE_CHECKPOINTS / folder.name).mkdir(parents=True, exist_ok=True)
                shutil.copy(folder / "log.jsonl", DRIVE_CHECKPOINTS / folder.name)

        def on_save(self, args, state, control, **kwargs):
            name = f"checkpoint-{state.global_step}"
            if DRIVE_CHECKPOINTS.parent.exists():
                shutil.copytree(folder / name, DRIVE_CHECKPOINTS / folder.name / name, dirs_exist_ok=True)
                print(f"  {name} copied to Drive", flush=True)

    return Progress()


def main(args) -> None:
    assert run_reward_tests(), "❌ Reward function tests failed — fix before training."
    print("✅ All reward tests passed.")

    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")   # vLLM frees its cache while we train
    from unsloth import FastLanguageModel  # must be first — patches trl/transformers/peft
    import yaml
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from vllm import SamplingParams

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m, l, t, smp = cfg["model"], cfg["lora"], cfg["training"], cfg["sampling"]

    # ── Questions ────────────────────────────────────────────────
    questions = {}
    for path in cfg["data"]["paths"]:
        with open(path, encoding="utf-8") as f:
            questions.update((r["id"], r) for r in map(json.loads, f))
    with open(args.probe, encoding="utf-8") as f:
        ids = learnable([json.loads(line) for line in f], m["max_seq_length"] - t["max_completion_length"])
    print(f"\n[Data] {len(ids)} questions are right in some attempts and wrong in others")
    if len(ids) < t["questions_per_step"]:
        raise RuntimeError("Too few questions to train on")

    # ── Model: one copy of the weights, shared by vLLM and the trainer ──
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m["name"], max_seq_length=m["max_seq_length"], load_in_4bit=m["load_in_4bit"],
        fast_inference=True, max_lora_rank=l["r"], gpu_memory_utilization=m["gpu_memory_utilization"])
    model = FastLanguageModel.get_peft_model(
        model, r=l["r"], lora_alpha=l["lora_alpha"], target_modules=l["target_modules"],
        use_gradient_checkpointing="unsloth", random_state=42)

    dataset = Dataset.from_list([
        {"prompt": build_prompt(tokenizer, questions[i]), "answer": str(questions[i]["answer"])} for i in ids])

    folder = Path(cfg["output"]["checkpoint_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    steps = args.max_steps or math.ceil(len(ids) / t["questions_per_step"] * t["epochs"])
    speed_test = args.max_steps is not None

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_reward(cfg["reward"])],
        train_dataset=dataset,
        callbacks=[make_callback(TrainerCallback, folder, args.max_minutes)],
        args=GRPOConfig(
            max_steps=steps,
            learning_rate=t["learning_rate"],
            warmup_steps=min(t["warmup_steps"], steps - 1),
            lr_scheduler_type=t["scheduler"],
            optim="adamw_8bit" if not args.cpu_test else "adamw_torch",
            max_grad_norm=t["max_grad_norm"],
            # TRL generates for all questions of a step at once, then trains on them in parts
            per_device_train_batch_size=t["num_generations"],
            gradient_accumulation_steps=t["questions_per_step"],
            num_generations=t["num_generations"],
            max_prompt_length=None,             # long prompts were left out above, never cut
            max_completion_length=t["max_completion_length"],
            temperature=smp["temperature"],
            beta=t["kl_coef"],
            bf16=not args.cpu_test,
            use_cpu=args.cpu_test,
            save_strategy="no" if speed_test else "steps",
            save_steps=t["save_steps"],
            logging_steps=1,
            output_dir=str(folder),
            report_to="none",
            seed=42,
            **({} if args.cpu_test else {"vllm_sampling_params": SamplingParams(
                min_p=smp["min_p"], top_p=1.0, top_k=-1, seed=42,
                stop=[tokenizer.eos_token], include_stop_str_in_output=True)}),
        ),
    )

    resume = None
    if args.resume:
        found = latest_checkpoint(folder, DRIVE_CHECKPOINTS / folder.name)
        if found:
            local = folder / found.name
            if found != local:
                shutil.copytree(found, local, dirs_exist_ok=True)
            resume = str(local)
            print(f"\n[Resume] from {found}")

    print(f"\n[Train] {steps} steps of {t['questions_per_step']} questions x {t['num_generations']} attempts")
    trainer.train(resume_from_checkpoint=resume)
    if speed_test:
        seconds = [json.loads(line)["seconds"] for line in open(folder / "log.jsonl")][1:steps]
        full = math.ceil(len(ids) / t["questions_per_step"] * t["epochs"])
        each = sum(seconds) / max(1, len(seconds))
        print(f"SPEED {each:.0f}s per step; {len(ids)} questions, {full} steps = {full * each / 3600:.1f} h")
        (folder / "log.jsonl").rename(folder / "speed_test.jsonl")
    print("GRPO FINISHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/grpo_v3.yaml")
    parser.add_argument("--probe", help="attempts made by 04_generate.py --probe")
    parser.add_argument("--max_steps", type=int, help="speed test: train this many steps, save nothing")
    parser.add_argument("--max_minutes", type=float, help="save and stop after this long")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu_test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--test-rewards", action="store_true", help="Run the reward tests and stop")
    args = parser.parse_args()
    if args.test_rewards:
        sys.exit(0 if run_reward_tests() else 1)
    if not args.probe:
        parser.error("--probe is needed")
    main(args)

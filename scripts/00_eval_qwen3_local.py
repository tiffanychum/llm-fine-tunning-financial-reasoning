"""
Qwen3-8B Local Baseline via OpenRouter  (no GPU required)
=========================================================

Calls qwen/qwen3-8b via the OpenRouter API on the frozen test set. Useful as a
quick look without a GPU. Do NOT compare it with the SFT score: the API serves
different weights precision and token limits. For the before/after comparison, run
scripts/00_eval_qwen3.py for both models.

Usage:
    # Set your key first (one-time):
    export OPENROUTER_API_KEY=sk-or-...

    # Full baseline:
    python scripts/00_eval_qwen3_local.py

    # Quick sanity check (10 examples):
    python scripts/00_eval_qwen3_local.py --limit 10

    # Resume if interrupted (already-completed examples are skipped):
    python scripts/00_eval_qwen3_local.py

Output:
    results/baseline_qwen3_api_v2/scores.json      — metrics
    results/baseline_qwen3_api_v2/samples.jsonl    — per-example completions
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
from utils import build_messages, compute_metrics, score_completion

load_dotenv()

DATA_PATH        = Path("data/processed/sft_test_v2.jsonl")
RESULTS_DIR      = Path("results/baseline_qwen3_api_v2")
SAMPLES_PATH     = RESULTS_DIR / "samples.jsonl"
SCORES_PATH      = RESULTS_DIR / "scores.json"

OPENROUTER_BASE  = "https://openrouter.ai/api/v1"
# Qwen3-8B on OpenRouter  (instruct variant follows the system prompt better)
DEFAULT_MODEL    = "qwen/qwen3-8b"

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def load_eval_data(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Eval data not found at {path}\n"
            "Run:  python scripts/01_data_pipeline.py --from-v1"
        )
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    if limit:
        examples = examples[:limit]
        print(f"  Limited to {limit} examples")
    print(f"  Loaded {len(examples)} examples from {path}")
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# API call
# ─────────────────────────────────────────────────────────────────────────────

async def call_qwen3(example: dict, client: AsyncOpenAI, model: str) -> tuple[str, bool]:
    """Returns (completion, hit_token_limit). Raises if the API call fails."""
    resp = await client.chat.completions.create(
        model=model,
        messages=build_messages(example),
        temperature=0,
        max_tokens=4096,
        extra_body={"reasoning": {"enabled": True}},
    )
    choice    = resp.choices[0]
    content   = choice.message.content or ""
    # OpenRouter returns the thinking in its own field, so put it back in the tags.
    reasoning = getattr(choice.message, "reasoning", None)
    if reasoning and "<think>" not in content:
        content = f"<think>\n{reasoning}\n</think>\n{content}"
    return content, choice.finish_reason == "length"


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

    # Load already-completed examples to support resume
    done_ids: set[str] = set()
    cached_results: list[dict] = []
    if SAMPLES_PATH.exists():
        with open(SAMPLES_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done_ids.add(r["id"])
                cached_results.append(r)
        if done_ids:
            print(f"  Resuming — {len(done_ids)} already evaluated, "
                  f"{len(examples) - len(done_ids)} remaining")

    to_run = [ex for ex in examples if ex["id"] not in done_ids]
    print(f"  Calling {model} for {len(to_run)} examples "
          f"(concurrency={max_concurrent})...")

    semaphore = asyncio.Semaphore(max_concurrent)

    async def eval_one(ex: dict) -> dict | None:
        async with semaphore:
            try:
                completion, cut_off = await call_qwen3(ex, client, model)
            except Exception as e:  # pylint: disable=broad-except
                # Not saved, so the next run tries it again. A failed call is not
                # a wrong answer.
                print(f"\n  API error on {ex['id']}: {e}")
                return None
            scored = score_completion(completion, ex["answer"])
            result = {**ex, "completion": completion, "hit_token_limit": cut_off, **scored}
            # Append immediately so partial results survive interruption
            with open(SAMPLES_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in result.items()
                                    if k != "context"}) + "\n")
            return result

    tasks = [eval_one(ex) for ex in to_run]
    new_results: list[dict] = []
    for coro in async_tqdm(asyncio.as_completed(tasks), total=len(tasks),
                           desc="Evaluating"):
        result = await coro
        if result is not None:
            new_results.append(result)

    failed = len(to_run) - len(new_results)
    if failed:
        print(f"  ⚠️  {failed} calls failed and are not in the score. Run this again to retry them.")
    wanted = {ex["id"] for ex in examples}
    return [r for r in cached_results if r["id"] in wanted] + new_results


# ─────────────────────────────────────────────────────────────────────────────
# Metrics & reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_report(metrics: dict, model: str, results: list[dict]) -> None:
    width = 60
    print(f"\n{'='*width}")
    print(f"  QWEN3-8B BASELINE  — {model}")
    print(f"{'='*width}")
    print(f"  Examples evaluated : {metrics['n']}")
    print(f"  Accuracy           : {metrics['accuracy']:.1%}")
    print(f"  Ignoring sign      : {metrics['accuracy_ignoring_sign']:.1%}")
    print(f"  Outcomes           : {metrics['outcomes']}")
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

    examples = load_eval_data(DATA_PATH, limit=limit)

    results = await run_eval(examples, client, model, max_concurrent)

    metrics = compute_metrics(results)
    print_report(metrics, model, results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCORES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"model": model, "eval_data": str(DATA_PATH),
             "tag": "baseline", "metrics": metrics},
            f, indent=2,
        )

    print(f"\n✅ Scores  → {SCORES_PATH}")
    print(f"   Samples → {SAMPLES_PATH}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3-8B on FinCoT test set via OpenRouter (no GPU needed)."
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

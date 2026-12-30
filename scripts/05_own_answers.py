"""
Picks the training examples from the model's own answers (made by 04_generate.py --own or --probe).

An answer is used only if it is right, finished, and fits in training. A question that the
model always gets right gives 1 example; one that it sometimes gets wrong gives up to 2,
so the training leans towards what the model still has to learn.

Usage: python scripts/05_own_answers.py own.jsonl
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("data/processed")
MAX_TOKENS = 4000       # prompt + answer; training allows 4096


def usable(r: dict) -> bool:
    return (r["correct"] and r["finished"] and r["has_think"] and r["has_answer"]
            and r["completion"].count("</think>") == 1 and r["completion"].rstrip().endswith("</answer>")
            and r["prompt_tokens"] + r["new_tokens"] <= MAX_TOKENS)


def pick(rows: list[dict], seed: int = 42) -> list[dict]:
    by_question = defaultdict(list)
    for r in rows:
        by_question[r["id"]].append(r)
    rng, out = random.Random(seed), []
    for i in sorted(by_question):
        attempts = by_question[i]
        good = list({r["completion"]: r for r in attempts if usable(r)}.values())
        rng.shuffle(good)
        out += good[:1 if all(r["correct"] for r in attempts) else 2]
    rng.shuffle(out)
    return out


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    questions = {r["id"]: r for name in ("sft_train_v3", "rl_raw_v3")
                 for r in map(json.loads, open(DATA / f"{name}.jsonl", encoding="utf-8"))}
    chosen = pick(rows)
    with open(DATA / "sft_own_v3.jsonl", "w", encoding="utf-8") as f:
        for r in chosen:
            q = questions[r["id"]]
            f.write(json.dumps({"id": r["id"], "question": q["question"], "context": q["context"],
                                "answer": q["answer"], "completion": r["completion"].strip()}) + "\n")
    asked = {r["id"] for r in rows}
    right = Counter(r["id"] for r in rows if r["correct"])
    lengths = sorted(r["new_tokens"] for r in chosen)
    report = {
        "questions": len(asked), "attempts": len(rows),
        "right_first_attempt": sum(r["correct"] for r in rows if r["attempt"] == 0) / len(asked),
        "never_right": len(asked) - len(right),
        "right_but_unusable": sum(r["correct"] and not usable(r) for r in rows),
        "examples": len(chosen), "questions_used": len({r["id"] for r in chosen}),
        "answer_tokens_median": lengths[len(lengths) // 2],
        "tokens_per_epoch": sum(r["prompt_tokens"] + r["new_tokens"] for r in chosen),
    }
    (DATA / "own_answers_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

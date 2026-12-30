"""
Makes the v3 data from the v2 data: same questions, same splits, better labels.

Usage: python scripts/01b_labels_v3.py        (no GPU, no download, a few seconds)

    train, val, rl   the rules in label_rules.py fix the sign, and drop an example
                     that has no single clear answer
    test             all 412 questions stay. The labels were read by hand against
                     their reasoning, and the changes are in data/test_labels_v3.json.
                     "clear": false marks a question with no single right answer.

Neither the rules nor the hand check used any model's answers.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from label_rules import check

PROCESSED_DIR = Path("data/processed")
TEST_REVIEW   = Path("data/test_labels_v3.json")
SPLITS = {"train": "sft_train", "val": "sft_val", "test": "sft_test", "rl": "rl_raw"}


def with_answer(example: dict, answer: str) -> dict:
    """The example with a new label, also in the <answer> tag of its trace."""
    trace = re.sub(r"<answer>.*?</answer>", f"<answer>{answer}</answer>",
                   example["reasoning_trace"], flags=re.DOTALL)
    return {**example, "answer": answer, "reasoning_trace": trace}


def relabel(examples: list[dict]) -> tuple[list[dict], Counter]:
    kept, reasons = [], Counter()
    for ex in examples:
        think = re.search(r"<think>(.*?)</think>", ex["reasoning_trace"], re.DOTALL)
        verdict = check(ex["answer"], ex["question"], think.group(1).strip() if think else "")
        reasons[verdict.reason] += 1
        if verdict.answer is not None:
            kept.append(with_answer(ex, verdict.answer))
    return kept, reasons


def review_test(examples: list[dict], review: dict) -> tuple[list[dict], Counter]:
    out, reasons = [], Counter()
    for ex in examples:
        r = review.get(ex["id"], {"was": ex["answer"], "answer": ex["answer"], "clear": True})
        if r["was"] != ex["answer"]:
            raise ValueError(f"{ex['id']}: the review was made for another version of the test set")
        reasons["unclear" if not r["clear"] else "ok" if r["answer"] == r["was"] else "corrected"] += 1
        out.append({**with_answer(ex, r["answer"]), "clear": r["clear"]})
    return out, reasons


def main() -> None:
    report = {}
    for split, name in SPLITS.items():
        with open(PROCESSED_DIR / f"{name}_v2.jsonl", encoding="utf-8") as f:
            before = [json.loads(line) for line in f]
        if split == "test":
            after, reasons = review_test(before, json.loads(TEST_REVIEW.read_text(encoding="utf-8")))
        else:
            after, reasons = relabel(before)
        path = PROCESSED_DIR / f"{name}_v3.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(ex) + "\n" for ex in after)
        report[path.stem] = {"before": len(before), "after": len(after), "labels": dict(reasons),
                             "md5": hashlib.md5(path.read_bytes()).hexdigest()}
        print(f"  {path.stem}: {len(before)} → {len(after)}  {dict(reasons)}")
    with open(PROCESSED_DIR / "data_report_v3.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

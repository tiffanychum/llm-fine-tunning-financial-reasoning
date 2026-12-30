"""
Compares the models in a file made by 04_generate.py with the base model.

Usage: python scripts/06_compare.py test.jsonl [--json scores.json]
       python scripts/06_compare.py val.jsonl --best      prints only the best adapter's name

p is an exact paired test (McNemar) on the questions where only one of the two is right.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import wilson_interval

RULES = {"strict": ("correct",), "ignoring_sign": ("correct", "sign")}


def paired_p(b: int, c: int) -> float:
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def compare(rows: list[dict], clear_only: bool) -> dict:
    by_model: dict[str, dict] = {}
    for r in rows:
        if r["clear"] or not clear_only:
            by_model.setdefault(r["model"], {})[r["id"]] = r
    ids = set(by_model["base"])
    if any(set(m) != ids for m in by_model.values()):
        raise ValueError("the models did not answer the same questions")
    out = {"n": len(ids)}
    for rule, ok in RULES.items():
        right = {m: {i for i in ids if a[i]["error_type"] in ok} for m, a in by_model.items()}
        out[rule] = {}
        for m, hit in right.items():
            only_base, only_this = len(right["base"] - hit), len(hit - right["base"])
            out[rule][m] = {"right": len(hit), "accuracy": round(len(hit) / len(ids), 4),
                            "ci95": [round(x, 4) for x in wilson_interval(len(hit), len(ids))],
                            "only_base": only_base, "only_this": only_this,
                            "p": round(paired_p(only_base, only_this), 4)}
    out["cut_off"] = {m: sum(not a["finished"] for a in d.values()) for m, d in by_model.items()}
    out["median_tokens"] = {m: sorted(a["new_tokens"] for a in d.values())[len(d) // 2]
                            for m, d in by_model.items()}
    return out


def best_adapter(rows: list[dict]) -> str:
    """Most strictly right answers on the clear questions. A tie goes to the earlier one."""
    strict = {m: s["right"] for m, s in compare(rows, True)["strict"].items() if m != "base"}
    return max(strict, key=strict.get)


def clear_win(rows: list[dict], name: str) -> bool:
    s = compare(rows, True)["strict"][name]
    return s["only_this"] > s["only_base"] and s["p"] < 0.05


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--json")
    p.add_argument("--best", action="store_true")
    p.add_argument("--clear-win", metavar="NAME", help="exit 0 if NAME clearly beats base, else 1")
    args = p.parse_args()
    data = [json.loads(line) for line in open(args.file, encoding="utf-8")]
    if args.clear_win:
        sys.exit(0 if clear_win(data, args.clear_win) else 1)
    if args.best:
        print(best_adapter(data))
    else:
        result = {"clear_questions": compare(data, True), "all_questions": compare(data, False)}
        print(json.dumps(result, indent=1))
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=1))

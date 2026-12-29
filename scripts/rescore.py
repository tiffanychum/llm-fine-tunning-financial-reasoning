"""
Score saved completions again after a change to the scoring rule. Needs no GPU.

Usage: python scripts/rescore.py results/<run>/<file>.jsonl [--show]
Each line needs "completion" and "answer". Prints the accuracy under the current rule.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import compute_metrics, extract_answer_from_tags, score_completion

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
for r in rows:
    before = r.get("correct")
    r.update(score_completion(r["completion"], r["answer"]))
    if "--show" in sys.argv and not (r["correct"] and before):
        text = " ".join((extract_answer_from_tags(r["completion"]) or "NO ANSWER TAG").split())
        print(r.get("row"), "OK " if r["correct"] else "BAD", r["error_type"],
              "want", r["answer"], "read", r["predicted"][:20] if r["predicted"] else None, "|", text[-130:])
print(json.dumps(compute_metrics(rows), indent=1))

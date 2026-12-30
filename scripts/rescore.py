"""
Score saved completions again after a change to the scoring rule. Needs no GPU.

Usage: python scripts/rescore.py results/<run>/<file>.jsonl [--labels data/test_labels_v3.json] [--show]
Each line needs "completion" and "answer". Prints the accuracy under the current rule.

--labels uses the hand-checked labels, matched by "row" (row 26 is test-00026), and
also prints the accuracy on the questions that have one clear answer.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import compute_metrics, extract_answer_from_tags, score_completion

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--labels")
parser.add_argument("--show", action="store_true")
args = parser.parse_args()

rows = [json.loads(line) for line in open(args.file) if line.strip()]
review = json.load(open(args.labels)) if args.labels else {}
for r in rows:
    if args.labels:
        fixed = review.get(f"test-{r['row']:05d}")
        if fixed and fixed["was"] != r["answer"]:
            sys.exit(f"row {r['row']}: the label is {r['answer']}, the review expected {fixed['was']}")
        r["answer"] = fixed["answer"] if fixed else r["answer"]
        r["clear"] = fixed["clear"] if fixed else True
    before = r.get("correct")
    r.update(score_completion(r["completion"], r["answer"]))
    if args.show and not (r["correct"] and before):
        text = " ".join((extract_answer_from_tags(r["completion"]) or "NO ANSWER TAG").split())
        print(r.get("row"), "OK " if r["correct"] else "BAD", r["error_type"],
              "want", r["answer"], "read", r["predicted"][:20] if r["predicted"] else None, "|", text[-130:])
print(json.dumps(compute_metrics(rows), indent=1))
if args.labels:
    print("Only the questions with one clear answer:")
    print(json.dumps(compute_metrics([r for r in rows if r["clear"]]), indent=1))

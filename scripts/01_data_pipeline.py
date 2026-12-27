"""
Data Pipeline (v2)
Loads FinCoT (which already has CoT reasoning traces) → checks labels → filters → splits.

Usage:
    # From Hugging Face. FinCoT is gated: accept its terms and set HF_TOKEN first.
    python scripts/01_data_pipeline.py

    # Without Hugging Face, from the v1 files already in data/processed/.
    # v1 did not keep FinCoT's Final_response, so a wrong label can only be
    # dropped here, not repaired.
    python scripts/01_data_pipeline.py --from-v1

Outputs (in data/processed/):
    sft_train_v2.jsonl   — training set
    sft_val_v2.jsonl     — for decisions during development
    sft_test_v2.jsonl    — frozen test set: use it only for the scores you report
    rl_raw_v2.jsonl      — questions for GRPO
    data_report_v2.json  — how many examples each step dropped

What changed from v1:
    1. Labels must agree with the conclusion of the reasoning (see labels.py).
    2. The split is by source document, so no filing is in both train and test.
    3. Examples too long for training are dropped here, not silently cut later.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))
from labels import label_is_supported, pick_answer

PROCESSED_DIR = Path("data/processed")

# Question + context + reasoning, in characters. About 6% of FinCoT holds a whole
# annual report (250,000+ characters), which cannot fit in max_seq_length=4096.
# 02_sft_qwen3.py checks the exact token count again.
MAX_CHARS = 12_000

VAL_FRACTION  = 0.05
TEST_FRACTION = 0.10


# ─────────────────────────────────────────────────────────────────
# STEP 1: Load and parse FinCoT
# ─────────────────────────────────────────────────────────────────

def parse_question_field(raw: str) -> tuple[str, str]:
    """
    Parse FinCoT's Question field into (context, question).

    Format:
        Please answer the given financial question based on the context.
        Context: [financial tables/text]
        Question: [the actual question]
        Answer:
    """
    ctx_match = re.search(r"Context:(.*?)Question:", raw, re.DOTALL)
    q_match   = re.search(r"Question:(.*?)(?:Answer:|$)", raw, re.DOTALL)

    context  = ctx_match.group(1).strip() if ctx_match else ""
    question = q_match.group(1).strip()   if q_match  else raw.strip()

    return context, question


def load_fincot() -> tuple[list[dict], list[dict]]:
    """
    Load and parse FinCoT SFT + RL splits.

    FinCoT columns:
      Question           — context + question bundled together
      Reasoning_process  — step-by-step CoT (what we use as the <think> block)
      Final_response     — narrative answer (we extract the number from here)
      Negative_*         — bad reasoning examples (not used here)

    Returns: (sft_examples, rl_examples)
    """
    from datasets import load_dataset
    from dotenv import load_dotenv

    load_dotenv()
    print("\n[Step 1] Loading TheFinAI/FinCoT...")
    sft_ds = load_dataset("TheFinAI/FinCoT", split="SFT")
    rl_ds  = load_dataset("TheFinAI/FinCoT", split="RL")
    print(f"  SFT split: {len(sft_ds)} examples")
    print(f"  RL split:  {len(rl_ds)} examples")

    def parse_example(ex: dict, source: str) -> Optional[dict]:
        context, question = parse_question_field(ex["Question"])
        reasoning         = ex["Reasoning_process"].strip()
        final_response    = ex["Final_response"].strip()

        if not question or not reasoning:
            return None

        # The number in Final_response that the reasoning also concludes
        answer_str = pick_answer(final_response, question, reasoning)
        if answer_str is None:
            return None

        # Build the formatted trace: wrap reasoning in <think> tags
        trace = f"<think>\n{reasoning}\n</think>\n<answer>{answer_str}</answer>"

        return {
            "source":         source,
            "question":       question,
            "context":        context,
            "answer":         answer_str,
            "reasoning_trace": trace,
        }

    sft_examples = []
    for ex in sft_ds:
        parsed = parse_example(ex, "fincot_sft")
        if parsed:
            sft_examples.append(parsed)

    rl_examples = []
    for ex in rl_ds:
        parsed = parse_example(ex, "fincot_rl")
        if parsed:
            rl_examples.append(parsed)

    print(f"  Parsed SFT: {len(sft_examples)} / {len(sft_ds)}")
    print(f"  Parsed RL:  {len(rl_examples)} / {len(rl_ds)}")
    return sft_examples, rl_examples


def reasoning_of(example: dict) -> str:
    m = re.search(r"<think>(.*?)</think>", example["reasoning_trace"], re.DOTALL)
    return m.group(1).strip() if m else ""


def load_v1() -> tuple[list[dict], list[dict]]:
    """Reuse the v1 files, and keep only the labels that pass the v2 check."""
    print("\n[Step 1] Loading the v1 files...")

    def read(name: str) -> list[dict]:
        with open(PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def keep(examples: list[dict], name: str) -> list[dict]:
        good = [ex for ex in examples
                if label_is_supported(ex["answer"], ex["question"], reasoning_of(ex))]
        print(f"  {name}: {len(good)} / {len(examples)} labels agree with their reasoning")
        return good

    return (keep(read("sft_train_v1") + read("sft_val_v1"), "SFT"),
            keep(read("rl_raw"), "RL"))


def clean(examples: list[dict]) -> list[dict]:
    """Drop repeated questions and examples too long for training."""
    seen, out = set(), []
    for ex in examples:
        key = (_norm(ex["context"]), _norm(ex["question"]))
        size = len(ex["context"]) + len(ex["question"]) + len(ex["reasoning_trace"])
        if key not in seen and size <= MAX_CHARS:
            seen.add(key)
            out.append(ex)
    print(f"  Drop repeats and too-long examples: {len(examples)} → {len(out)}")
    return out


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


# ─────────────────────────────────────────────────────────────────
# STEP 2: Difficulty filter
# ─────────────────────────────────────────────────────────────────

def is_too_easy(example: dict) -> bool:
    """
    Filter out trivially easy questions that require no calculation.
    Easy = single lookup, yes/no, name/date questions.
    """
    q = example["question"].lower()

    calc_keywords = [
        "percent", "change", "growth", "ratio", "margin", "increase",
        "decrease", "compare", "average", "total", "difference", "rate",
        "return", "yield", "cagr", "how much", "calculate", "by how",
    ]
    has_calc = any(kw in q for kw in calc_keywords)

    trivial_patterns = [
        r"what (is|was|were) the (?:name|date|location)",
        r"(name|identify|list|which) the",
        r"(true|false):",
        r"yes or no",
    ]
    is_trivial = any(re.search(p, q) for p in trivial_patterns)

    return is_trivial or not has_calc


def apply_difficulty_filter(examples: list[dict]) -> list[dict]:
    print("\n[Step 2] Applying difficulty filter...")
    before = len(examples)
    hard   = [ex for ex in examples if not is_too_easy(ex)]
    print(f"  {before} → {len(hard)} ({len(hard)/before:.0%} kept)")
    return hard


# ─────────────────────────────────────────────────────────────────
# STEP 3: Quality filter
# ─────────────────────────────────────────────────────────────────

def passes_quality_filter(example: dict) -> tuple[bool, dict]:
    """
    Returns (passes, scores) for each example.
    Checks 5 criteria; requires 4/5 to pass. The label itself is checked in step 1.
    """
    trace   = example.get("reasoning_trace", "")
    context = example.get("context", "")

    think_match = re.search(r"<think>(.*?)</think>", trace, re.DOTALL)
    if not think_match:
        return False, {"fail": "no_think_block"}
    reasoning = think_match.group(1)

    scores = {
        # Must have structured tags
        "has_think_block":      bool(think_match),
        "has_answer_tag":       bool(re.search(r"<answer>.+?</answer>", trace)),

        # Reasoning must show arithmetic work
        "has_calc_steps":       len(re.findall(
            r"(Step \d|[\+\-×÷=]|subtract|divide|multiply|add|calculat|percent|ratio)",
            reasoning, re.IGNORECASE
        )) >= 3,

        # Reasoning must reference numbers from the financial context
        "uses_context_numbers": any(
            num in reasoning
            for num in re.findall(r"\b\d[\d,\.]+\b", context)[:8]
        ),

        # Must be substantive (not a one-liner)
        "sufficient_length":    len(reasoning.split()) >= 40,
    }

    passed = sum(scores.values()) >= 4
    return passed, scores


def apply_quality_filter(examples: list[dict]) -> list[dict]:
    print("\n[Step 3] Applying quality filter...")
    before  = len(examples)
    passed  = []
    reasons = {}

    for ex in examples:
        ok, scores = passes_quality_filter(ex)
        if ok:
            passed.append(ex)
        else:
            # Track which check is failing most
            for k, v in scores.items():
                if not v:
                    reasons[k] = reasons.get(k, 0) + 1

    print(f"  {before} → {len(passed)} ({len(passed)/before:.0%} kept)")
    if reasons:
        print("  Top failure reasons:")
        for k, n in sorted(reasons.items(), key=lambda x: -x[1])[:3]:
            print(f"    {k}: {n} examples")
    return passed


# ─────────────────────────────────────────────────────────────────
# STEP 4: Split by document, then save
# ─────────────────────────────────────────────────────────────────

def group_by_document(examples: list[dict]) -> list[int]:
    """
    Give each example a document number.

    FinCoT asks several questions about one filing, and reuses a filing with small
    text changes. Two contexts are the same document if they share 30% or more of
    their 10-word sequences. Sequences found in more than 10 contexts are ignored,
    because they are standard legal wording.
    """
    contexts: dict[str, int] = {}
    context_of = []
    for ex in examples:
        key = _norm(ex["context"]) or _norm(ex["question"])
        context_of.append(contexts.setdefault(key, len(contexts)))

    sequences = []
    where = defaultdict(list)
    for i, text in enumerate(contexts):
        words = re.findall(r"[a-z0-9.]+", text)
        seqs = {zlib.crc32(" ".join(words[j:j + 10]).encode())
                for j in range(max(1, len(words) - 9))}
        sequences.append(len(seqs))
        for x in seqs:
            where[x].append(i)

    shared = Counter()
    for ids in where.values():
        if 1 < len(ids) <= 10:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    shared[ids[a], ids[b]] += 1

    parent = list(range(len(contexts)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), n in shared.items():
        if n / min(sequences[a], sequences[b]) >= 0.3:
            parent[root(a)] = root(b)
    return [root(c) for c in context_of]


def split_by_document(sft: list[dict], rl: list[dict]) -> dict[str, list[dict]]:
    """Put each document in one split. RL questions on val/test documents are dropped."""
    docs = group_by_document(sft + rl)
    sft_docs, rl_docs = docs[:len(sft)], docs[len(sft):]

    order = sorted(set(sft_docs))
    random.Random(42).shuffle(order)
    size = Counter(sft_docs)
    split_of, filled = {}, 0
    for doc in order:
        if filled < TEST_FRACTION * len(sft):
            split_of[doc] = "test"
        elif filled < (TEST_FRACTION + VAL_FRACTION) * len(sft):
            split_of[doc] = "val"
        else:
            split_of[doc] = "train"
        filled += size[doc]

    out = {"train": [], "val": [], "test": [], "rl": []}
    for ex, doc in zip(sft, sft_docs):
        out[split_of[doc]].append({**ex, "doc": doc})
    for ex, doc in zip(rl, rl_docs):
        if split_of.get(doc) not in ("val", "test"):
            out["rl"].append({**ex, "doc": doc})
    return out


def save(splits: dict[str, list[dict]], report: dict) -> None:
    names = {"train": "sft_train_v2", "val": "sft_val_v2", "test": "sft_test_v2", "rl": "rl_raw_v2"}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report["files"] = {}
    for split, name in names.items():
        path = PROCESSED_DIR / f"{name}.jsonl"
        rows = [{"id": f"{split}-{i:05d}", **ex} for i, ex in enumerate(splits[split])]
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        report["files"][name] = {"n": len(rows), "md5": digest,
                                 "documents": len({r["doc"] for r in rows})}
        print(f"  {name}: {len(rows)} examples  |  hash: {digest[:8]}...")
    with open(PROCESSED_DIR / "data_report_v2.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n  ✅ Files saved to: {PROCESSED_DIR.resolve()}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main(from_v1: bool = False) -> None:
    sft, rl = load_v1() if from_v1 else load_fincot()
    report = {"source": "v1 files" if from_v1 else "TheFinAI/FinCoT",
              "sft_checked_labels": len(sft), "rl_checked_labels": len(rl)}

    sft = apply_quality_filter(apply_difficulty_filter(clean(sft)))
    # RL examples: no quality filter needed (GRPO does not train on the reasoning)
    rl  = apply_difficulty_filter(clean(rl))
    report.update(sft_after_filters=len(sft), rl_after_filters=len(rl))

    print("\n[Step 4] Splitting by document and saving...")
    save(split_by_document(sft, rl), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-v1", action="store_true",
                        help="Clean the existing v1 files instead of downloading FinCoT")
    main(parser.parse_args().from_v1)

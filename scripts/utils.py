"""
Shared prompt, scoring and checkpoint helpers — used by all scripts.

Training, evaluation and GRPO must all import the prompt from here. A different
prompt in any one of them makes their scores incomparable.
"""

import math
import re
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────
# Prompt (single source of truth)
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a financial analyst expert. "
    "You first think about the reasoning process as an internal monologue "
    "and then provide the user with the answer. "
    "Respond in the following format:\n"
    "<think>\n...\n</think>\n<answer>\n...\n</answer>"
)


def build_messages(example: dict) -> list[dict]:
    """System + user messages for one example. The context is never cut."""
    context  = example.get("context", "")
    question = example.get("question", "")
    user = (
        f"Financial Context:\n{context}\n\nQuestion: {question}"
        if context else
        f"Question: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user},
    ]


# ─────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────

def is_year(token: str) -> bool:
    """A bare four-digit integer from 1900 to 2100, such as 2014."""
    return bool(re.fullmatch(r"\d{4}", token)) and 1900 <= int(token) <= 2100


def extract_number(text: str) -> Optional[float]:
    """First number in a string. Years are skipped if there is any other number."""
    if not text:
        return None
    cleaned = text.replace(",", "").replace("$", "").replace("%", "").strip()
    # Handle M/B suffixes
    mult = 1.0
    if re.search(r"\d\s*[Mm]$", cleaned):
        mult, cleaned = 1e6, cleaned[:-1]
    elif re.search(r"\d\s*[Bb]$", cleaned):
        mult, cleaned = 1e9, cleaned[:-1]
    found = re.findall(r"(?:(?<![\w.])-)?\d*\.?\d+", cleaned)
    if not found:
        return None
    not_years = [n for n in found if not is_year(n)]
    return float((not_years or found)[0]) * mult


def answers_match(predicted: Optional[float], ground_truth: str, tolerance: float = 0.01) -> bool:
    """
    Returns True if the predicted value is within `tolerance` (default 1%) of ground truth.
    Falls back to string comparison for non-numeric answers.
    """
    if predicted is None:
        return False
    true_val = extract_number(ground_truth)
    if true_val is None:
        # String fallback
        return str(predicted).strip().lower() == ground_truth.strip().lower()
    if abs(true_val) < 1e-9:
        return abs(predicted) < 1e-9
    return abs(predicted - true_val) / abs(true_val) < tolerance


def extract_answer_from_tags(text: str) -> Optional[str]:
    """Pull the content from <answer>...</answer> tags."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def classify_error(predicted: Optional[float], ground_truth: str) -> str:
    """Why an answer is right or wrong: correct, no_answer, sign, scale or wrong_value."""
    if predicted is None:
        return "no_answer"
    if answers_match(predicted, ground_truth):
        return "correct"
    if answers_match(-predicted, ground_truth):
        return "sign"
    if any(answers_match(predicted * k, ground_truth) for k in (100, 0.01, 1e3, 1e-3, 1e6, 1e-6)):
        return "scale"
    return "wrong_value"


def score_completion(completion: str, ground_truth: str) -> dict:
    """
    Returns a breakdown dict:
      has_think  — model used a non-empty <think> block
      has_answer — model used <answer> tag
      correct    — final answer is numerically correct (within 1%, sign must match)
      score      — combined float 0.0–1.0
      error_type — see classify_error
    """
    has_think  = bool(re.search(r"<think>\s*[^\s<].*?</think>", completion, re.DOTALL))
    has_answer = bool(re.search(r"<answer>.+?</answer>", completion, re.DOTALL))
    answer_str = extract_answer_from_tags(completion)
    predicted  = extract_number(answer_str) if answer_str else None
    correct    = answers_match(predicted, ground_truth)

    if has_think and has_answer and correct:
        score = 1.0
    elif has_answer and correct:
        score = 0.8   # right answer but skipped think block
    elif has_think and has_answer:
        score = 0.2   # right format, wrong answer
    elif has_answer:
        score = 0.1
    else:
        score = 0.0

    return {
        "has_think":    has_think,
        "has_answer":   has_answer,
        "correct":      correct,
        "score":        score,
        "predicted":    str(predicted) if predicted is not None else answer_str,
        "error_type":   classify_error(predicted, ground_truth),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def compute_metrics(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {}
    n_correct = sum(1 for r in results if r["correct"])
    low, high = wilson_interval(n_correct, n)
    errors: dict[str, int] = {}
    for r in results:
        errors[r["error_type"]] = errors.get(r["error_type"], 0) + 1
    metrics = {
        "n":                 n,
        "accuracy":          n_correct / n,
        "accuracy_ci95":     [round(low, 4), round(high, 4)],
        # FinCoT often writes "fell by 28%" with the label 28, so a correct -28 fails
        # the strict check. Report this number next to accuracy.
        "accuracy_ignoring_sign":
            sum(1 for r in results if r["error_type"] in ("correct", "sign")) / n,
        "format_think_pct":  sum(1 for r in results if r["has_think"]) / n,
        "format_answer_pct": sum(1 for r in results if r["has_answer"]) / n,
        "mean_score":        sum(r["score"] for r in results) / n,
        "outcomes":          errors,
    }
    if all("hit_token_limit" in r for r in results):
        # A high value means the model was cut off, so accuracy is understated.
        metrics["hit_token_limit_pct"] = sum(1 for r in results if r["hit_token_limit"]) / n
    return metrics


# ─────────────────────────────────────────────────────────────────
# Checkpoints
# ─────────────────────────────────────────────────────────────────

def latest_checkpoint(*folders) -> Optional[Path]:
    """Highest-numbered checkpoint-N in the first folder that has one.

    Sorted by number: sorted by name, checkpoint-900 comes after checkpoint-1098.
    """
    for folder in folders:
        found = [p for p in Path(folder).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
        if found:
            return max(found, key=lambda p: int(p.name.split("-")[-1]))
    return None

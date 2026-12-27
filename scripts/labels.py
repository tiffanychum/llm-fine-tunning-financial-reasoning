"""
Finds the numeric answer in FinCoT's text, and checks it.

v1 took the first decimal number with a regex that could not read numbers of four
or more digits without commas. "2014" became "201", so about 12% of the labels were
pieces of years. It also often took an input ("from $120.5 to $150.2, up 24.6%").

v2 keeps a label only if the conclusion of the example's own reasoning agrees.
An example with no clear answer is dropped, because a wrong label is worse than
a missing one.
"""

import re
from typing import NamedTuple, Optional

from utils import is_year

CONCLUSION_CHARS = 300

_NUMBER = re.compile(
    r"(?<![\w.,])(?P<sign>[-−]?)\s?(?P<cur>[$£€]?)\s?(?P<sign2>[-−]?)"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<pct>\s?%|\s?percent\b)?(?![\d])"
)
_PERCENT_QUESTION = re.compile(r"percent|%|growth rate|\bmargin\b")


class Number(NamedTuple):
    text: str       # digits only, with sign: "-1234.5"
    value: float
    is_percent: bool


def find_numbers(text: str) -> list[Number]:
    """All numbers in the text except plain years such as 2014."""
    out = []
    for m in _NUMBER.finditer(text):
        raw = m["num"]
        if is_year(raw) and not m["cur"] and not m["pct"]:
            continue
        digits = raw.replace(",", "")
        # "2015-2016" and "10-5" are ranges or sums, not negative numbers: the
        # look-behind already requires a non-word character before the sign.
        sign = "-" if (m["sign"] or m["sign2"]) else ""
        out.append(Number(sign + digits, float(sign + digits), bool(m["pct"])))
    return out


def _close(a: float, b: float) -> bool:
    a, b = abs(a), abs(b)
    return abs(a - b) <= max(1e-9, 0.01 * b)


def label_is_supported(label: str, question: str, reasoning: str) -> bool:
    """True if the reasoning's conclusion contains the label.

    The sign is ignored, because "fell by 5%" and "-5%" are the same conclusion.
    For a percentage question, the label must match a percentage in the conclusion.
    """
    value = float(label)
    conclusion = find_numbers(reasoning.strip()[-CONCLUSION_CHARS:])
    if _PERCENT_QUESTION.search(question.lower()):
        percents = [n for n in conclusion if n.is_percent]
        conclusion = percents or conclusion
    return any(_close(n.value, value) for n in conclusion)


def pick_answer(final_response: str, question: str, reasoning: str) -> Optional[str]:
    """The one number in final_response that the reasoning also concludes, or None."""
    numbers = find_numbers(final_response)
    if _PERCENT_QUESTION.search(question.lower()):
        numbers = [n for n in numbers if n.is_percent] or numbers
    supported = [n for n in numbers if label_is_supported(n.text, question, reasoning)]
    if not supported:
        return None
    if any(not _close(n.value, supported[0].value) for n in supported):
        return None     # two different answers fit, so the label would be a guess
    return supported[0].text

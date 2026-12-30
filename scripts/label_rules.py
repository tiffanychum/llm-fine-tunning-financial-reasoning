"""
Label rules added in v3. They read only the question and the example's own
reasoning, never a model's answers.

v2 made sure that a label appears in the conclusion of its reasoning. That left
three kinds of bad label:
  1. Several answers. "What was X, and what was Y?" has two answers but one label.
  2. Sign. The same -5% change was labelled "5" in one row and "-5" in another.
  3. Wrong pick. The label is an input, or a piece of a name: 500 from "S&P 500".

Convention for signs: a question about a change, growth or an increase gets a
negative label when the value fell. A question that already says "decrease" or
"decline" gets a positive label.
"""

import re
from typing import NamedTuple, Optional

from labels import Number, _close, find_numbers


class Verdict(NamedTuple):
    answer: Optional[str]   # None: no single clear answer
    reason: str             # "ok", "sign", or why it is unclear


# ── 1. Questions that ask for several numbers ────────────────────

_ASK = r"(?:what|how (?:much|many|did|does|do|was|is|has)|by how|which)\b"
_TWO_ASKS = re.compile(rf"\b{_ASK}.*(?:\band|[,;?.])\s+(?:\w+\W+){{0,6}}?{_ASK}")
_PAIR = re.compile(
    r"\brespectively\b.*\?|\bwhat (?:were|are) the percentages\b"
    r"|\b(?:change|amount|difference|absolute|total|ratio|value) and (?:the )?(?:\w+ )?"
    r"(?:percent(?:age)?|percentage change|growth|average|rate|interest rate|proportion|ratio)\b"
    r"|\band (?:its|their|the) (?:\w+ ){0,3}(?:change|average|ratio|percentage|proportion)\b.*\brepresent"
    r"|\band what (?:percentage|percent|portion|proportion|is|was|were|are|did|does)\b"
    r"|\band how\b"
)
_TWO_YEARS = re.compile(
    r"\b(?:19|20)\d\d\b[\s,]*(?:and\s+)?(?:for |in |december 31 ?,? ?)*(?:19|20)\d\d\b")
_COMBINES = re.compile(
    r"average|\bsum\b|combined|mean|between|\bfrom\b|chang|differ|ratio|increas|decreas"
    r"|declin|cumulative|aggregate|grow|compar|percent|portion|relative|total amount")


def asks_for_several(question: str) -> bool:
    q = " ".join(question.lower().split())
    if _TWO_ASKS.search(q) or _PAIR.search(q):
        return True
    return bool(_TWO_YEARS.search(q)) and not _COMBINES.search(q)


def is_yes_no(question: str) -> bool:
    return bool(re.match(r"(?:did|does|do|is|are|was|were|has|have|can)\b", question.strip().lower()))


# ── 2. Is the label the answer that the reasoning ends on? ───────

_NAMES = re.compile(r"s\s?&\s?p\s*(?:500|400|600|100)|401\s?\(?\s?k\s?\)?|russell \d+|fortune \d+"
                    r"|\b(?:january|february|march|april|may|june|july|august|september|october"
                    r"|november|december)\s+\d{1,2}\b(?!\s*%)|\b\d{1,2}/\d{1,2}/\d{2,4}\b", re.I)
_RATIO = re.compile(r"\b(\d[\d,.]*\d|\d)\s?(?::|to)\s?(\d[\d,.]*\d|\d)\b")
# "$1.3 billion a year out of this $3.3 billion", "the 6.25% notes"
_NOT_A_RESULT = re.compile(r"(?:\b(?:out of|divided by|(?:from|of) (?:this|that)(?: total)?(?: of)?)\s+\$?[\d,.]*\d"
                           r"|\d[\d,.]*\s?% (?:senior |convertible |subordinated )*(?:notes|bonds|debentures))", re.I)
_SCALES = (1, 100, 0.01, 1000, 0.001)


def sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    return re.split(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z$])", text)


def same(a: float, b: float) -> bool:
    return any(_close(a * s, b) for s in _SCALES)


def _numbers(text: str) -> list[Number]:
    return find_numbers(_NAMES.sub(" ", text))


def is_final_answer(label: str, question: str, reasoning: str) -> bool:
    """True if the label is what the reasoning ends on, and not an input."""
    value = float(label)
    asked = _numbers(question)
    if any(_close(n.value, value) for n in asked):
        return False                        # the question already gives this number
    if value == 100 and "return" in question.lower():
        return False                        # the $100 start of a stock chart

    with_numbers = [s for s in sentences(reasoning) if _numbers(s)]
    if not with_numbers:
        return False
    last = _numbers(with_numbers[-1])
    if "ratio" in question.lower():
        for a, b in _RATIO.findall(with_numbers[-1]):
            a, b = float(a.replace(",", "")), float(b.replace(",", ""))
            if b not in (0, 1) and (_close(a, value) or _close(b, value)):
                return False                # "13 to 14" is one answer, 0.93, not 13
    if any(re.sub(r"[^\d.]", "", num).strip(".") == label.lstrip("-")
           for num in _NOT_A_RESULT.findall(with_numbers[-1])):
        return False
    if same(last[-1].value, value):
        others = [n for n in last if n.is_percent and not same(n.value, value)
                  and not any(_close(n.value, a.value) for a in asked)]
        return not (others and " and " in question.lower())

    # "The answer is 37.8%. That checks out against $1.2 million." is also fine,
    # if the label is the only percentage (for a percentage question) at the end.
    end = _numbers(" ".join(with_numbers[-3:]))
    percents = [n for n in end if n.is_percent]
    return bool(percents) and all(same(n.value, value) for n in percents) and \
        bool(re.search(r"percent|%|rate|margin|portion|return|yield", question.lower()))


# ── 3. Sign ──────────────────────────────────────────────────────

_ASKS_DOWN = re.compile(r"\b(?:decreas|declin|reduc|drop|fall|fell|shrink|less\b|lower)")
_ASKS_CHANGE = re.compile(r"\bchange[ds]?\b|\bgrowth\b|\bgrow\b|\bgrew\b|\bincreas")
_PERCENT_CHANGE = re.compile(r"\b(?:percent(?:age|ual)?|net) change\b|\bgrowth rate\b|\brate of growth\b")
# "What portion of the change was due to X?" asks for a share, not for a change
_SHARE = re.compile(r"\brelated to\b|\battribut|\bdue to\b|\baccount(?:s|ed)? for\b|\brepresent"
                    r"|\b(?:portion|proportion|share) of\b|\baverage (?:annual )?(?:increase|change|growth)"
                    r"|accounting change|change in control|\bas a percent(?:age)? of\b"
                    r"|\bpercent(?:age)? of (?:the )?total\b")
_DOWN = re.compile(
    r"\b(?:decreas|declin|reduc|drop|fell\b|fall|shr[aiu]nk|lower|down\b|negative|dip|less\b|contract(?:ed|ion)\b)")
_UP = re.compile(r"\b(?:increas|r[io]se|rising|grew|grow|growth|up\b|higher|jump|climb|gain|surge|uptick)")


def direction(value: float, reasoning: str) -> str:
    """'down', 'up', 'mixed' or 'unknown', from the sentences that state the value."""
    minus = down = up = 0
    # "10.5 - 1.2" is a subtraction, not a negative number
    for s in sentences(re.sub(r"[-−]\s+(?=[$\d])", "minus ", reasoning)):
        hits = [n for n in _numbers(s) if same(n.value, value)]
        if not hits:
            continue
        minus += any(n.value < 0 for n in hits)
        low = re.sub(r"wrap(?:ping|s)? (?:it|this|things|that)?(?: all)? ?up|sum(?:ming)? (?:it|this)?(?: all)? ?up"
                     r"|adds? up|lines? up|(?:break|boil)\w* (?:it |this )?down|round\w* (?:it )?(?:up|down)"
                     r"|growth rate|percentage (?:increase|decrease)/", " ", s.lower())
        d, u = bool(_DOWN.search(low)), bool(_UP.search(low))
        down += d and not u
        up += u and not d
    if minus and not up or down and not up:
        return "down"
    if up and not (minus or down):
        return "up"
    return "mixed" if (up or down or minus) else "unknown"


def sign_rule(question: str) -> str:
    q = question.lower()
    if re.search(r"\bratio\b|\babsolute\b", q) or _SHARE.search(q) and not _PERCENT_CHANGE.search(q):
        return "keep"
    if re.search(r"increase\s*/\s*\(?\s*decrease", q):
        return "signed"
    change = _ASKS_CHANGE.search(q)
    down = _ASKS_DOWN.search(q)
    if down and not (change and change.start() < down.start()):
        return "positive"
    return "signed" if change else "keep"


def check(label: str, question: str, reasoning: str) -> Verdict:
    """The v3 label, or None when the example has no single clear answer."""
    if is_yes_no(question):
        return Verdict(None, "yes/no question")
    if asks_for_several(question):
        return Verdict(None, "asks for several numbers")
    if not is_final_answer(label, question, reasoning):
        return Verdict(None, "label is not the final answer")

    magnitude, rule = label.lstrip("-"), sign_rule(question)
    way = direction(float(label), reasoning)
    new = label
    if rule == "signed" and way == "mixed":
        if not label.startswith("-"):
            return Verdict(None, "direction is unclear")
        # The label is already negative, and the reasoning also writes it that way
    if rule == "signed" and way == "down":
        new = "-" + magnitude
    elif rule == "signed" and way == "up" or rule == "positive" and way in ("down", "mixed"):
        new = magnitude
    return Verdict(new, "ok" if new == label else "sign")

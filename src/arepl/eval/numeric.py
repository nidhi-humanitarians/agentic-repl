"""Our DocFinQA scoring rule (the dataset ships no official scorer; see RESEARCH_PLAN.md §5.1).

A prediction is correct if, after parsing both as numbers and allowing a x100 difference
between a percentage and a fraction, it either
  (a) equals the gold value once rounded to the gold answer's number of decimal places, or
  (b) is within 1% relative difference of the gold value.
Yes/no and other non-numeric gold answers need an exact match after the HippoRAG 2
normalization. Unparseable predictions are wrong.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..data.schema import normalize_answer

REL_TOL = 0.01
_UNIT_WORDS = r"\b(millions?|billions?|thousands?|mm|bn|usd|dollars?|per\s*cent|percent)\b"
_NUM = re.compile(r"\(?-?\d*\.?\d+\)?")


@dataclass
class ParsedNumber:
    value: float
    decimals: int
    percent: bool


def parse_number(s: str) -> ParsedNumber | None:
    if s is None:
        return None
    t = str(s).strip().lower()
    t = t.replace("\\n", " ").replace("\\t", " ")
    percent = "%" in t or re.search(r"\bper\s*cent\b|\bpercent\b", t) is not None
    t = re.sub(_UNIT_WORDS, " ", t)
    t = t.replace("$", " ").replace("%", " ").replace(",", "").replace("−", "-")
    t = re.sub(r"(?<=[-(])\s+", "", t)       # "- 5" -> "-5", "( 5" -> "(5"
    m = _NUM.search(t)
    if not m:
        return None
    raw = m.group(0)
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.strip("()")
    try:
        value = float(raw)
    except ValueError:
        return None
    if negative:
        value = -value
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    return ParsedNumber(value, decimals, percent)


def _close(candidate: float, gold: ParsedNumber) -> bool:
    if abs(round(candidate, gold.decimals) - gold.value) < 10 ** -(gold.decimals + 6):
        return True
    if gold.value == 0:
        return abs(candidate) < 1e-9
    return abs(candidate - gold.value) / abs(gold.value) <= REL_TOL


def is_correct(prediction: str, gold_answers: list[str]) -> bool:
    for gold in gold_answers:
        g = parse_number(gold)
        if g is None or normalize_answer(gold) in ("yes", "no"):
            if normalize_answer(prediction) == normalize_answer(gold):
                return True
            continue
        p = parse_number(prediction)
        if p is None:
            continue
        if any(_close(c, g) for c in (p.value, p.value * 100, p.value / 100)):
            return True
    return False

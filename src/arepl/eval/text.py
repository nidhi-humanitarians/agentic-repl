"""Exact match and word-overlap F1, following HippoRAG 2's MRQA-style scorer.

Each prediction is scored against every gold answer and the best score is kept.
"""
from __future__ import annotations

from collections import Counter

from ..data.schema import normalize_answer


def exact_match(prediction: str, gold_answers: list[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in gold_answers))


def _f1(prediction: str, gold: str) -> float:
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    shared = sum((Counter(p) & Counter(g)).values())
    if shared == 0:
        return 0.0
    precision, recall = shared / len(p), shared / len(g)
    return 2 * precision * recall / (precision + recall)


def f1(prediction: str, gold_answers: list[str]) -> float:
    return max((_f1(prediction, g) for g in gold_answers), default=0.0)

"""Dataset registry. Build everything with `python scripts/build_data.py`, then:

    from arepl.data import load
    collections, questions = load("musique_val_tune")

`collections` maps a collection name to its passages (most datasets have one collection;
DocFinQA has one per report).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .schema import Passage, Question, read_passages, read_questions
from .sources import ROOT

DATA_DIR = ROOT / "data"

VALIDATION = ("musique_val_tune", "musique_val_heldout", "docfinqa_val")
TEST = ("musique_test", "hotpotqa_test", "lveval_test", "docfinqa_test")
DATASETS = VALIDATION + TEST

# which folder holds the passages for each dataset
COLLECTION_DIR = {
    "musique_val_tune": "musique_val", "musique_val_heldout": "musique_val",
    "docfinqa_val": "docfinqa_val", "docfinqa_test": "docfinqa_test",
    "musique_test": "musique_test", "hotpotqa_test": "hotpotqa_test", "lveval_test": "lveval_test",
}


def load(name: str) -> tuple[dict[str, list[Passage]], list[Question]]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {DATASETS}")
    qdir: Path = DATA_DIR / name
    pdir: Path = DATA_DIR / COLLECTION_DIR[name]
    if not (qdir / "questions.jsonl").exists():
        raise FileNotFoundError(f"{name} is not built yet: run scripts/build_data.py")
    collections: dict[str, list[Passage]] = defaultdict(list)
    for p in read_passages(pdir):
        collections[p.collection].append(p)
    return dict(collections), read_questions(qdir)

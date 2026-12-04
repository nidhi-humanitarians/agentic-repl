"""The standard format every dataset is converted to.

Saved as:
    data/<collection>/passages.parquet   a collection to search (may be shared by datasets)
    data/<dataset>/questions.jsonl       one question per line; each names its collection
    data/<dataset>/report.json           counts and check results from the loader
"""
from __future__ import annotations

import json
import re
import string
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


ANSWER_TYPES = ("short_phrase", "number", "letter")


@dataclass
class Passage:
    id: str            # unique within its collection, e.g. "p004821"
    title: str         # Wikipedia title or nearest heading; may be ""
    text: str
    collection: str    # e.g. "musique_test" or "docfinqa_val/3fa9c1d2e4b5"
    source: str        # where it came from, for tracing (file and position)


@dataclass
class Question:
    id: str                    # the dataset's own ID
    question: str
    gold_answers: list[str]    # answer first, then aliases; scorer takes the best match
    answer_type: str           # one of ANSWER_TYPES
    collection: str            # which collection to search
    gold_passages: list[str] = field(default_factory=list)  # passage IDs, where known
    meta: dict = field(default_factory=dict)                 # hops, question type, ...

    def __post_init__(self):
        if self.answer_type not in ANSWER_TYPES:
            raise ValueError(f"unknown answer type {self.answer_type!r}")
        if not self.gold_answers:
            raise ValueError(f"question {self.id} has no gold answer")


_PASSAGE_FIELDS = ("id", "title", "text", "collection", "source")


def save_passages(out_dir: Path, passages: list[Passage]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # imported here so the REPL worker never loads pyarrow: its file access can't be blocked
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {k: [getattr(p, k) for p in passages] for k in _PASSAGE_FIELDS}
    schema = pa.schema([(k, pa.string()) for k in _PASSAGE_FIELDS])
    pq.write_table(pa.table(cols, schema=schema), out_dir / "passages.parquet")


def save_questions(out_dir: Path, questions: list[Question]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def save_report(out_dir: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def read_passages(out_dir: Path) -> list[Passage]:
    import pyarrow.parquet as pq
    rows = pq.read_table(out_dir / "passages.parquet").to_pylist()
    return [Passage(**r) for r in rows]


def read_questions(out_dir: Path) -> list[Question]:
    with open(out_dir / "questions.jsonl", encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f]


# --- helpers shared by loaders and checks -------------------------------------------

def normalize_answer(s: str) -> str:
    """Same normalization as HippoRAG 2's scorer (MRQA style): lowercase, drop
    punctuation, drop the articles a/an/the, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def count_words(texts: Iterable[str]) -> int:
    return sum(len(t.split()) for t in texts)


def collection_stats(passages: list[Passage]) -> dict:
    words = count_words(p.text for p in passages)
    return {"passages": len(passages), "words": words,
            "tokens_est": round(words * 1.33), "pages_est": round(words / 500)}


def unique(items: list) -> list:
    return list(dict.fromkeys(items))

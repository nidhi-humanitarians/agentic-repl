"""BM25 keyword index over one collection. No model calls.

Title and text are indexed together. Passages and queries go through the same steps:
lowercase, remove accents, drop possessive and contraction endings, split on spaces and
punctuation, drop common words, stem. Numbers keep their decimals and lose thousands
commas ("5,830.5" -> "5830.5"). One-character words are kept, except "a".

Saved under indexes/<collection>/<fingerprint>/. The fingerprint covers the passages, the
settings and the library versions, so any change causes a rebuild.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import unicodedata
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
from bm25s.stopwords import STOPWORDS_EN_PLUS

from ..data.schema import Passage

ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = ROOT / "indexes"
PASSAGES = "passages.jsonl"

K1, B, METHOD = 1.5, 0.75, "lucene"
# The 179-word list contains single letters (s, t, d, m, o, y, i) that matter in names
# ("Vitamin D", "World War I"), so of the one-character words only "a" is dropped.
STOPWORDS = frozenset(w for w in STOPWORDS_EN_PLUS if len(w) > 1) | {"a"}
FORMAT_VERSION = 2     # of the saved files
TOKENIZER_VERSION = 1  # raise this whenever tokenize() changes

_ENDINGS = re.compile(r"(?<=\w)'(?:s|t|d|m|ll|re|ve)\b")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")
_local = threading.local()  # a Stemmer object must not be shared between threads


def _stem(words: list[str]) -> list[str]:
    if not hasattr(_local, "stemmer"):
        _local.stemmer = Stemmer.Stemmer("english")
    return _local.stemmer.stemWords(words)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _ENDINGS.sub("", text.replace("’", "'"))
    text = _THOUSANDS.sub("", text)
    return _stem([w for w in _TOKEN.findall(text) if w not in STOPWORDS])


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def fingerprint(passages: list[Passage]) -> str:
    h = hashlib.sha256(json.dumps(
        [K1, B, METHOD, FORMAT_VERSION, TOKENIZER_VERSION, sorted(STOPWORDS), version("bm25s"),
         version("PyStemmer"), unicodedata.unidata_version]).encode())
    for p in passages:
        h.update(json.dumps([p.id, p.title, p.text, p.collection, p.source]).encode())
    return h.hexdigest()[:16]


class BM25Index:
    def __init__(self, passages: list[Passage], model: bm25s.BM25):
        self.passages, self._model = passages, model
        self._vocab = model.vocab_dict

    @classmethod
    def build(cls, passages: list[Passage]) -> "BM25Index":
        if not passages:
            raise ValueError("cannot index an empty collection")
        tokens = [tokenize(f"{p.title}\n{p.text}") for p in passages]
        if not any(tokens):
            raise ValueError("no indexable words in this collection")
        model = bm25s.BM25(k1=K1, b=B, method=METHOD, backend="numpy")
        model.index(tokens, show_progress=False)
        return cls(passages, model)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Best passages first. Ties go to the earlier passage; passages that share no
        word with the query are never returned."""
        words = [w for w in tokenize(query) if w in self._vocab]
        if not words or k < 1:
            return []
        scores = self._model.get_scores(words)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.passages[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, folder: Path) -> None:
        self._model.save(str(folder / "bm25"), show_progress=False)
        # JSON lines, not parquet: the REPL worker must not load pyarrow (see worker.py)
        with open(folder / PASSAGES, "w", encoding="utf-8", newline="\n") as f:
            for p in self.passages:
                f.write(json.dumps(asdict(p)) + "\n")

    @classmethod
    def load(cls, folder: Path) -> "BM25Index":
        model = bm25s.BM25.load(str(folder / "bm25"), show_progress=False)
        with open(folder / PASSAGES, encoding="utf-8") as f:
            return cls([Passage(**json.loads(line)) for line in f], model)


def load_or_build(collection: str, passages: list[Passage],
                  index_dir: Path = INDEX_DIR) -> tuple[BM25Index, bool]:
    """Returns (index, was_built). Built in a temporary folder and then renamed, so an
    interrupted build never leaves a half-written index behind."""
    folder = index_dir / collection / fingerprint(passages)
    if (folder / PASSAGES).exists():
        return BM25Index.load(folder), False
    index = BM25Index.build(passages)
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=folder.parent))
    try:
        index.save(tmp)
        os.replace(tmp, folder)
    except OSError:
        if not (folder / PASSAGES).exists():  # not simply another process's build
            raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return index, True

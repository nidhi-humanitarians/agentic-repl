"""Embedding search. The vectors are computed elsewhere (notebooks/embed_nvembed.py, on a free
GPU) and read here. Similarity is the dot product of normalized vectors, as in HippoRAG 2.

The vector file must come from exactly these texts: hashes of every passage and question are
stored with the vectors and checked when loading.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..data.schema import Passage, Question
from .bm25 import Hit

MODEL = "nvidia/NV-Embed-v2"
REVISION = "3fa59658547db50a1e8e3346cf057fd0c77ed6ef"
# from HippoRAG's code, prompts/linking.py ("query_to_passage"); passages get no instruction
INSTRUCTION = "Given a question, retrieve relevant documents that best answer the question."
MAX_LENGTH = 2048


def passage_text(p: Passage) -> str:
    return f"{p.title}\n{p.text}"          # as HippoRAG's main.py builds its documents


def export_rows(passages: list[Passage], questions: list[Question]) -> list[dict]:
    """What the GPU notebook needs: texts only, never gold answers or gold passages."""
    return ([{"kind": "passage", "id": p.id, "text": passage_text(p)} for p in passages]
            + [{"kind": "question", "id": q.id, "text": q.question} for q in questions])


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DenseIndex:
    def __init__(self, passages: list[Passage], vectors: np.ndarray, queries: dict[str, np.ndarray],
                 questions: dict[str, str]):
        self.passages, self._v, self._q, self._questions = passages, vectors, queries, questions

    @classmethod
    def load(cls, path: Path, passages: list[Passage]) -> "DenseIndex":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            ids, hashes = [str(x) for x in z["ids"]], [str(x) for x in z["hashes"]]
            kinds, vectors = [str(x) for x in z["kinds"]], z["vectors"].astype(np.float32)
        expected = {"model": MODEL, "revision": REVISION, "instruction": INSTRUCTION, "max_length": MAX_LENGTH}
        wrong = {k: meta.get(k) for k in expected if meta.get(k) != expected[k]}
        if wrong:
            raise ValueError(f"{path.name} was made with other settings: {wrong}")
        if not (len(ids) == len(hashes) == len(kinds) == len(vectors)):
            raise ValueError(f"{path.name} is incomplete")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or (norms == 0).any():
            raise ValueError(f"{path.name} contains invalid vectors")
        vectors = vectors / norms
        rows = {(k, i): n for n, (k, i) in enumerate(zip(kinds, ids))}
        if len(rows) != len(ids):
            raise ValueError(f"{path.name} contains duplicate IDs")
        order = []
        for p in passages:
            n = rows.get(("passage", p.id))
            if n is None or hashes[n] != digest(passage_text(p)):
                raise ValueError(f"{path.name} does not match passage {p.id}; export and embed again")
            order.append(n)
        if sum(k == "passage" for k in kinds) != len(passages):
            raise ValueError(f"{path.name} has passages that are not in this collection")
        qs = {i: n for (k, i), n in rows.items() if k == "question"}
        return cls(passages, vectors[order], {i: vectors[n] for i, n in qs.items()},
                   {i: hashes[n] for i, n in qs.items()})

    def search(self, q: Question, k: int = 5) -> list[Hit]:
        if q.id not in self._q or self._questions[q.id] != digest(q.question):
            raise KeyError(f"question {q.id} has no embedding; export and embed again")
        scores = self._v @ self._q[q.id]
        top = np.argsort(-scores, kind="stable")[:k]      # ties: collection order
        return [Hit(self.passages[i], float(scores[i])) for i in top]

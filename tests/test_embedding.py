"""Embedding retrieval, with made-up vectors: no GPU, no network."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.baselines.embedding import build_messages, extract_answer  # noqa: E402
from arepl.data.schema import Passage, Question  # noqa: E402
from arepl.index import dense  # noqa: E402
from arepl.index.dense import DenseIndex, digest, export_rows  # noqa: E402

PS = [Passage(id=f"p00000{i}", title=f"T{i}", text=f"text {i}", collection="c", source="s") for i in range(3)]
Q = Question(id="q1", question="Who?", gold_answers=["SECRETGOLD"], answer_type="short_phrase", collection="c",
             gold_passages=["p000001"])
VEC = [[1, 0], [0, 2], [3, 3], [0, 5]]       # three passages, then the question


def save(path, rows=None, vectors=VEC, **meta):
    rows = rows or export_rows(PS, [Q])
    m = {"model": dense.MODEL, "revision": dense.REVISION, "instruction": dense.INSTRUCTION,
         "max_length": dense.MAX_LENGTH, **meta}
    np.savez(path, vectors=np.array(vectors, dtype=np.float16), ids=np.array([r["id"] for r in rows]),
             kinds=np.array([r["kind"] for r in rows]), hashes=np.array([digest(r["text"]) for r in rows]),
             meta=np.array(json.dumps(m)))
    return path


def test_search_ranks_by_direction_not_length(tmp_path):
    hits = DenseIndex.load(save(tmp_path / "v.npz"), PS).search(Q, 3)
    assert [h.passage.id for h in hits] == ["p000001", "p000002", "p000000"]
    assert hits[0].score == pytest.approx(1) and hits[1].score == pytest.approx(0.7071, abs=1e-3)


def test_row_order_does_not_matter(tmp_path):
    rows = export_rows(PS, [Q])
    ix = DenseIndex.load(save(tmp_path / "v.npz", rows[::-1], VEC[::-1]), PS)
    assert [h.passage.id for h in ix.search(Q, 2)] == ["p000001", "p000002"]


def test_export_has_no_gold():
    rows = export_rows(PS, [Q])
    assert "SECRETGOLD" not in str(rows) and all(set(r) == {"kind", "id", "text"} for r in rows)
    assert rows[0]["text"] == "T0\ntext 0" and rows[-1] == {"kind": "question", "id": "q1", "text": "Who?"}


def test_wrong_files_are_refused(tmp_path):
    f = tmp_path / "v.npz"
    changed = [Passage(**{**PS[0].__dict__, "text": "new"}), *PS[1:]]
    with pytest.raises(ValueError, match="does not match"):
        DenseIndex.load(save(f), changed)
    with pytest.raises(ValueError, match="not in this collection"):
        DenseIndex.load(save(f), PS[:2])
    with pytest.raises(ValueError, match="other settings"):
        DenseIndex.load(save(f, model="other"), PS)
    with pytest.raises(ValueError, match="invalid"):
        DenseIndex.load(save(f, vectors=[[0, 0], *VEC[1:]]), PS)
    with pytest.raises(ValueError, match="invalid"):
        DenseIndex.load(save(f, vectors=[[float("nan"), 1], *VEC[1:]]), PS)
    with pytest.raises(ValueError, match="incomplete"):
        DenseIndex.load(save(f, vectors=VEC[:3]), PS)
    ix = DenseIndex.load(save(f), PS)
    with pytest.raises(KeyError):
        ix.search(Question(**{**Q.__dict__, "question": "Other?"}), 1)


def test_messages_follow_hipporag():
    m = build_messages("Where?", PS[:2])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[-1]["content"] == ("Wikipedia Title: T0\ntext 0\n\nWikipedia Title: T1\ntext 1\n\n"
                                "Question: Where?\nThought: ")
    assert "Neville A. Stanton" in m[1]["content"] and m[2]["content"].endswith("Answer: 1862.")
    assert build_messages("Other?", [])[-1]["content"] == "Question: Other?\nThought: "   # template not changed


def test_answer_extraction_matches_hipporag():
    assert extract_answer("Thought: x.\nAnswer: Lyon.") == "Lyon."
    assert extract_answer("no marker") == "no marker"
    assert extract_answer("Answer: a Answer: b") == "a"


def test_notebook_uses_the_same_settings():
    tree = ast.parse((ROOT / "notebooks" / "embed_nvembed.py").read_text(encoding="utf-8"))
    found = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            t = n.targets[0]
            names = [t] if isinstance(t, ast.Name) else t.elts if isinstance(t, ast.Tuple) else []
            vals = n.value.elts if isinstance(n.value, ast.Tuple) else [n.value]
            for a, b in zip(names, vals):
                if isinstance(b, ast.Constant):
                    found[a.id] = b.value
    assert (found["MODEL"], found["REVISION"], found["INSTRUCTION"], found["MAX_LENGTH"]) == (
        dense.MODEL, dense.REVISION, dense.INSTRUCTION, dense.MAX_LENGTH)

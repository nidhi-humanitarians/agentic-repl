"""Tests for the loaders, the DocFinQA chunker and our numeric scoring rule.

The tests in the second half check built data and are skipped until
`scripts/build_data.py` has been run.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arepl.data import DATA_DIR, TEST, VALIDATION, load  # noqa: E402
from arepl.data.docfinqa import chunk_report  # noqa: E402
from arepl.data.schema import Question, normalize_answer  # noqa: E402
from arepl.eval.numeric import is_correct, parse_number  # noqa: E402


# --- unit tests ---------------------------------------------------------------------

def test_normalize_matches_hipporag():
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("A Tale, of Two") == "tale of two"


def test_question_requires_answer_and_known_type():
    with pytest.raises(ValueError):
        Question(id="x", question="q", gold_answers=[], answer_type="short_phrase", collection="c")
    with pytest.raises(ValueError):
        Question(id="x", question="q", gold_answers=["a"], answer_type="essay", collection="c")


@pytest.mark.parametrize("s,value,decimals,percent", [
    ("93.5%", 93.5, 1, True), ("127.40", 127.40, 2, False), (".2", 0.2, 1, False),
    ("$ 108 million", 108, 0, False), ("1,234", 1234, 0, False), ("(5.2)", -5.2, 1, False),
    ("-3%", -3, 0, True), ("4.9\\n", 4.9, 1, False),
])
def test_parse_number(s, value, decimals, percent):
    p = parse_number(s)
    assert p is not None and abs(p.value - value) < 1e-9
    assert p.decimals == decimals and p.percent == percent


@pytest.mark.parametrize("pred,gold,ok", [
    ("11.9", "11.9%", True),       # same number, unit dropped
    ("0.119", "11.9%", True),      # fraction vs percentage (x100)
    ("11.94", "11.9%", True),      # rounds to the gold's 1 decimal place
    ("11.85", "11.9%", True),      # within 1% relative
    ("12.5", "11.9%", False),
    ("688", "688", True), ("690", "688", True), ("700", "688", False),
    ("yes", "yes", True), ("no", "yes", False),
    ("not stated", "5.2", False),
])
def test_numeric_rule(pred, gold, ok):
    assert is_correct(pred, [gold]) is ok


def test_chunker_keeps_tables_and_titles():
    text = ("# ITEM 7. MANAGEMENT\n\n" + " ".join(["word"] * 120) + "\n\n"
            "| Year | Revenue |\n| :--- | :--- |\n| 2018 | 5,830 |\n| 2017 | 5,210 |\n\n"
            + " ".join(["more"] * 700))
    chunks = chunk_report(text)
    assert all(t == "ITEM 7. MANAGEMENT" for t, _ in chunks)
    assert any("| 2018 | 5,830 |" in c and "| 2017 | 5,210 |" in c for _, c in chunks)
    assert all(len(c.split()) <= 350 for _, c in chunks)


def test_chunker_does_not_strand_headings():
    text = "# PART I\n\n# ITEM 1. BUSINESS\n\n" + " ".join(["word"] * 280)
    chunks = chunk_report(text)
    assert len(chunks) == 1 and chunks[0][0] == "ITEM 1. BUSINESS"


def test_chunker_splits_long_tables_with_header():
    rows = "\n".join(f"| row{i} | " + " ".join(["v"] * 8) + " |" for i in range(200))
    chunks = chunk_report("| Name | Value |\n| :--- | :--- |\n" + rows)
    assert len(chunks) > 1
    assert all(c.startswith("| Name | Value |") for _, c in chunks)


# --- checks on built data -----------------------------------------------------------

def built(name):
    return (DATA_DIR / name / "questions.jsonl").exists()


EXPECTED = {"musique_val_tune": 700, "musique_val_heldout": 700, "docfinqa_val": 780,
            "musique_test": 1000, "hotpotqa_test": 1000, "lveval_test": 124,
            "docfinqa_test": 922}


@pytest.mark.parametrize("name", VALIDATION + TEST)
def test_counts_and_collections(name):
    if not built(name):
        pytest.skip("not built")
    colls, qs = load(name)
    assert len(qs) == EXPECTED[name]
    assert len({q.id for q in qs}) == len(qs)
    for q in qs:
        assert q.collection in colls, f"{q.id}: collection {q.collection} missing"
        ids = {p.id for p in colls[q.collection]}
        assert set(q.gold_passages) <= ids


def test_validation_and_test_disjoint():
    if not all(built(n) for n in VALIDATION + TEST):
        pytest.skip("not built")
    result = json.loads((DATA_DIR / "_cross_checks" / "report.json").read_text())
    assert all(v == 0 for k, v in result.items() if not k.startswith("note_"))


def test_musique_val_separation():
    if not built("musique_val_tune"):
        pytest.skip("not built")
    r = json.loads((DATA_DIR / "musique_val" / "report.json").read_text())
    for k in ("halves_share_question_ids", "halves_share_sub_questions",
              "halves_share_supporting_passages", "collection_passages_also_in_test_collection",
              "sub_questions_shared_with_test"):
        assert r[k] == 0, k

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arepl.data.schema import Passage  # noqa: E402
from arepl.index import BM25Index, load_or_build, tokenize  # noqa: E402
from arepl.index.bm25 import fingerprint  # noqa: E402


def P(i, title, text):
    return Passage(id=f"p{i}", title=title, text=text, collection="c", source="s")


DOCS = [P(0, "Harbor Light", "A film directed by Jane Doe in 1934."),
        P(1, "Jane Doe", "Jane Doe was born in Lyon."),
        P(2, "Vitamin D", "Revenue was 5,830 in 2018."),
        P(3, "Beyoncé", "A singer.")]


@pytest.mark.parametrize("text,tokens", [
    ("The directed directing", ["direct", "direct"]),
    ("Beyoncé", tokenize("beyonce")),
    ("Film X", ["film", "x"]), ("Vitamin D", ["vitamin", "d"]), ("World War I", ["world", "war", "i"]),
    ("Blair's", ["blair"]), ("Blair’s", ["blair"]),
    ("5,830.5", ["5830.5"]), ("1,234,567", ["1234567"]), ("1,2,3", ["1", "2", "3"]),
    ("Rother-class foo_bar", ["rother", "class", "foo", "bar"]),
    ("the of and", []), ("", []), ("— !?", []),
])
def test_tokenize(text, tokens):
    assert tokenize(text) == tokens


def test_search_uses_title_stems_and_numbers():
    ix = BM25Index.build(DOCS)
    assert ix.search("who directs Harbor Light")[0].passage.id == "p0"
    assert ix.search("beyonce")[0].passage.id == "p3"
    assert ix.search("5830")[0].passage.id == "p2"
    assert ix.search("vitamin d")[0].passage.id == "p2"


def test_no_match_empty_and_small_k():
    ix = BM25Index.build(DOCS)
    assert ix.search("zzzz") == ix.search("the of") == ix.search("") == ix.search("lyon", 0) == []
    assert len(ix.search("jane doe", 1)) == 1
    assert all(h.score > 0 for h in ix.search("jane doe zzzz", 100))


def test_ties_are_stable():
    ix = BM25Index.build([P(i, "", "apple pear plum") for i in range(50)])
    assert [h.passage.id for h in ix.search("apple", 5)] == [f"p{i}" for i in range(5)]


def test_save_load_gives_identical_results(tmp_path):
    a, built = load_or_build("c/x", DOCS, tmp_path)
    b, rebuilt = load_or_build("c/x", DOCS, tmp_path)
    assert built and not rebuilt and a.passages == b.passages
    for q in ("jane doe", "lyon film 1934", "zzzz", "vitamin d"):
        assert a.search(q) == b.search(q)
    assert not list(tmp_path.rglob(".building-*"))


def test_changed_text_rebuilds(tmp_path):
    load_or_build("c", DOCS, tmp_path)
    changed = DOCS[:-1] + [P(3, "Beyoncé", "A different text.")]
    assert fingerprint(changed) != fingerprint(DOCS)
    assert load_or_build("c", changed, tmp_path)[1]


def test_matches_bm25_by_hand():
    """Lucene BM25: idf = ln(1 + (N-n+.5)/(n+.5)); tf part = f/(f + k1(1-b+b*len/avg))."""
    import math
    docs = [P(0, "", "apple apple pear"), P(1, "", "pear"), P(2, "", "plum fig")]
    s = BM25Index.build(docs).search("apple")
    idf = math.log(1 + (3 - 1 + .5) / 1.5)
    expected = idf * 2 / (2 + 1.5 * (1 - .75 + .75 * 3 / 2))
    assert len(s) == 1 and s[0].score == pytest.approx(expected, rel=1e-4)


def test_empty_collection_is_an_error():
    with pytest.raises(ValueError):
        BM25Index.build([])

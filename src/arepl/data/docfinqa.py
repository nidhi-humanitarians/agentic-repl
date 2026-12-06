"""DocFinQA validation split (kensho/DocFinQA, dev.json, 780 questions) and test split
(test.json, 922 questions, a one-time set added 2026-12-05; built the same way).

Each question comes with one full financial report (Markdown-like text: "# " headings,
"| ... |" tables, tabs in place of spaces). Each distinct report becomes its own small
collection "docfinqa_val/<12-character hash>", split into ~200-300-word chunks:
  - split at blank lines into blocks;
  - a "# " heading becomes the title of the chunks that follow it;
  - tables are kept whole up to 600 words; longer tables are split by rows, repeating
    the header rows in each piece;
  - blocks are grouped into chunks of about 300 words: a block that would push a chunk
    past 300 starts a new chunk, unless the current chunk is still under 50 words
    (for example only headings), in which case it absorbs the block (so a text chunk is
    at most ~350 words);
  - a single text block over 300 words is cut into 250-word pieces;
  - a table piece over 300 words (one huge row) stands alone.
"""
from __future__ import annotations

import hashlib
import re

import ijson

from ..eval.numeric import parse_number
from .schema import Passage, Question, collection_stats, normalize_answer
from .sources import fetch

# dataset -> (raw file, expected questions, question-ID tag)
SPLITS = {"docfinqa_val": ("dev.json", 780, "dev"), "docfinqa_test": ("test.json", 922, "test")}
TARGET_MAX, TABLE_MAX, SPLIT_AT, MIN_KEEP = 300, 600, 250, 50


def _clean(text: str) -> str:
    return text.replace("\\t", " ").replace("\t", " ").replace("\r", "")


def _words(s: str) -> int:
    return len(s.split())


def _table_pieces(block: str) -> list[str]:
    if _words(block) <= TABLE_MAX:
        return [block]
    lines = block.split("\n")
    header = lines[:2] if len(lines) > 2 and set(lines[1].replace("|", "").strip()) <= set(":- ") else lines[:1]
    body = lines[len(header):]
    pieces, cur = [], []
    for line in body:
        if cur and _words("\n".join(header + cur + [line])) > TARGET_MAX:
            pieces.append("\n".join(header + cur))
            cur = []
        cur.append(line)
    if cur:
        pieces.append("\n".join(header + cur))
    return pieces


def _text_pieces(block: str) -> list[str]:
    w = block.split()
    if len(w) <= TARGET_MAX:
        return [block]
    return [" ".join(w[i:i + SPLIT_AT]) for i in range(0, len(w), SPLIT_AT)]


def chunk_report(text: str) -> list[tuple[str, str]]:
    """Return (title, text) chunks for one report."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", _clean(text)) if b.strip()]
    chunks, cur, cur_title, title = [], [], "", ""

    def flush():
        nonlocal cur
        if cur:
            chunks.append((cur_title, "\n\n".join(cur)))
            cur = []

    for b in blocks:
        size = sum(_words(x) for x in cur)
        if b.startswith("#"):
            if size >= MIN_KEEP:      # a small chunk (e.g. only headings) keeps growing
                flush()
            title = b.lstrip("#").strip()[:200]
            cur_title = title
            cur.append(b)
            continue
        is_table = b.lstrip().startswith("|")
        for piece in (_table_pieces(b) if is_table else _text_pieces(b)):
            size = sum(_words(x) for x in cur)
            if cur and size >= MIN_KEEP and size + _words(piece) > TARGET_MAX:
                flush()
            if not cur:
                cur_title = title
            cur.append(piece)
            if _words(piece) > TARGET_MAX:  # an oversized table piece closes its chunk
                flush()
    flush()
    return chunks


def build(name: str = "docfinqa_val"):
    filename, expected, tag = SPLITS[name]
    path = fetch("kensho/DocFinQA", filename)
    passages, questions, seen = [], [], set()
    unparseable, nonnumeric = [], 0
    with open(path, "rb") as f:
        for i, s in enumerate(ijson.items(f, "item")):
            ctx = s["Context"]
            doc = hashlib.sha256(ctx.encode("utf-8")).hexdigest()[:12]
            coll = f"{name}/{doc}"
            if doc not in seen:
                seen.add(doc)
                for j, (title, text) in enumerate(chunk_report(ctx)):
                    passages.append(Passage(id=f"p{j:06d}", title=title, text=text,
                                            collection=coll, source=f"{filename}[{i}]"))
            ans = str(s["Answer"]).strip()
            if normalize_answer(ans) in ("yes", "no"):
                nonnumeric += 1
            elif parse_number(ans) is None:
                unparseable.append(ans)
            questions.append(Question(
                id=f"docfinqa_{tag}_{i:04d}", question=s["Question"], gold_answers=[ans],
                answer_type="number", collection=coll, gold_passages=[],
                meta={"doc": doc, "has_program": bool(s.get("Program"))}))
    if len(questions) != expected:
        raise RuntimeError(f"{name}: expected {expected} questions, got {len(questions)}")

    per_doc = {}
    for p in passages:
        per_doc.setdefault(p.collection, []).append(p)
    sizes = sorted(collection_stats(v)["pages_est"] for v in per_doc.values())
    report = {
        "dataset": name, "source": f"kensho/DocFinQA {filename}",
        "questions": len(questions), "expected_questions": expected,
        "reports": len(per_doc),
        "report_pages_est": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "chunks_total": len(passages), "all_chunks": collection_stats(passages),
        "yes_no_answers": nonnumeric,
        "gold_answers_not_parseable_as_numbers": len(unparseable),
        "unparseable_examples": unparseable[:20],
        "note": "no gold supporting passages in DocFinQA",
    }
    return passages, questions, report

"""Test sets from the HippoRAG 2 release (osunlp/HippoRAG_2).

Each dataset has <name>.json (questions) and <name>_corpus.json (the pooled collection).
Gold answers follow HippoRAG 2's own `get_gold_answers`: `answer` (or `gold_ans`),
plus `answer_aliases`, de-duplicated, so our scores match theirs.
"""
from __future__ import annotations

import json

import ijson

from .schema import Passage, Question, collection_stats, normalize_answer, unique
from .sources import fetch

REPO = "osunlp/HippoRAG_2"
EXPECTED = {"musique": 1000, "hotpotqa": 1000, "lveval": 124}


def _load_corpus(name: str, coll: str) -> list[Passage]:
    path = fetch(REPO, f"{name}_corpus.json")
    rows = json.load(open(path, encoding="utf-8"))
    return [Passage(id=f"p{i:06d}", title=r.get("title") or "", text=r["text"],
                    collection=coll, source=f"{name}_corpus.json[{i}]")
            for i, r in enumerate(rows)]


def _gold_answers(sample: dict) -> list[str]:
    # mirrors HippoRAG 2 main.py get_gold_answers for these three datasets
    gold = sample.get("answer", sample.get("gold_ans"))
    answers = [gold] if isinstance(gold, str) else list(gold)
    answers.extend(sample.get("answer_aliases", []) or [])
    return unique([a for a in answers if isinstance(a, str) and a.strip()])


def _hops(musique_id: str) -> int:
    return int(musique_id.split("hop")[0])


def load_musique() -> tuple[list[Passage], list[Question], dict]:
    coll = "musique_test"
    passages = _load_corpus("musique", coll)
    by_key = {(p.title, p.text): p.id for p in passages}
    raw = json.load(open(fetch(REPO, "musique.json"), encoding="utf-8"))
    questions, missing = [], 0
    for s in raw:
        gold = []
        for para in s["paragraphs"]:
            if str(para["is_supporting"]).lower() == "true":
                pid = by_key.get((para["title"], para["paragraph_text"]))
                if pid is None:
                    missing += 1
                else:
                    gold.append(pid)
        questions.append(Question(
            id=s["id"], question=s["question"], gold_answers=_gold_answers(s),
            answer_type="short_phrase", collection=coll, gold_passages=unique(gold),
            meta={"hops": _hops(s["id"]), "has_aliases": bool(s.get("answer_aliases"))}))
    report = {"gold_passages_missing_from_collection": missing}
    return passages, questions, report


def load_hotpotqa() -> tuple[list[Passage], list[Question], dict]:
    coll = "hotpotqa_test"
    passages = _load_corpus("hotpotqa", coll)
    by_title = {}
    for p in passages:
        by_title.setdefault(p.title, []).append(p.id)
    raw = json.load(open(fetch(REPO, "hotpotqa.json"), encoding="utf-8"))
    questions, missing, ambiguous = [], 0, 0
    for s in raw:
        sf = s["supporting_facts"]
        if isinstance(sf, str):  # some releases store it as text; this one doesn't
            sf = json.loads(sf.replace("'", '"'))
        gold = []
        for title, _sent in sf:
            ids = by_title.get(title, [])
            missing += not ids
            ambiguous += len(ids) > 1
            gold.extend(ids[:1])
        questions.append(Question(
            id=s["_id"], question=s["question"], gold_answers=_gold_answers(s),
            answer_type="short_phrase", collection=coll, gold_passages=unique(gold),
            meta={"type": s.get("type"), "level": s.get("level")}))
    report = {"gold_passages_missing_from_collection": missing,
              "gold_titles_matching_several_passages": ambiguous}
    return passages, questions, report


def load_lveval() -> tuple[list[Passage], list[Question], dict]:
    """LV-Eval has no gold supporting passages. Instead we check that each gold answer
    appears somewhere in the collection, so every question is answerable from it."""
    coll = "lveval_test"
    passages = _load_corpus("lveval", coll)
    path = fetch(REPO, "lveval.json")  # ~200 MB: stream it, skipping the long contexts
    questions = []
    with open(path, "rb") as f:
        for s in ijson.items(f, "item"):
            s = {k: v for k, v in s.items() if k not in ("context", "distractor")}
            questions.append(Question(
                id=str(s["id"]), question=s["question"], gold_answers=_gold_answers(s),
                answer_type="short_phrase", collection=coll, gold_passages=[],
                meta={"dataset": s.get("dataset"), "other_answers": s.get("answers")}))
    haystack = " " + normalize_answer(" ".join(p.text for p in passages)) + " "
    not_found = [q.id for q in questions
                 if not any(f" {normalize_answer(a)} " in haystack for a in q.gold_answers)]
    # finer check for those: share of the answer's words found together in one passage
    words = [set(normalize_answer(p.text).split()) for p in passages]
    coverage = {}
    for q in questions:
        if q.id in not_found:
            toks = set(normalize_answer(q.gold_answers[0]).split())
            coverage[q.id] = round(max((len(toks & w) / len(toks) for w in words), default=0), 2) if toks else 0
    report = {"note": "LV-Eval has no gold supporting passages; passage titles are empty",
              "answers_not_found_in_collection": len(not_found),
              "of_those_all_answer_words_in_one_passage": sum(1 for c in coverage.values() if c == 1.0),
              "of_those_only_partly_present": sum(1 for c in coverage.values() if c < 1.0),
              "answers_not_found_ids": not_found}
    return passages, questions, report


LOADERS = {"musique_test": ("musique", load_musique),
           "hotpotqa_test": ("hotpotqa", load_hotpotqa),
           "lveval_test": ("lveval", load_lveval)}


def build(name: str):
    short, fn = LOADERS[name]
    passages, questions, report = fn()
    report = {"dataset": name, "source": f"{REPO} (HippoRAG 2 release)",
              "questions": len(questions), "expected_questions": EXPECTED[short],
              "collection": collection_stats(passages),
              "questions_with_gold_passages": sum(1 for q in questions if q.gold_passages),
              **report}
    if len(questions) != EXPECTED[short]:
        raise RuntimeError(f"{name}: expected {EXPECTED[short]} questions, got {len(questions)}")
    return passages, questions, report

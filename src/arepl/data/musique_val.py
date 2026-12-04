"""MuSiQue validation sets, drawn from the official MuSiQue TRAINING split.

Why the training split: the development split shares single-step sub-questions with the
HippoRAG 2 MuSiQue test set (1,114 of the 1,417 non-test development questions share at
least one), because MuSiQue composes questions from reused steps. The training split shares
none (measured 2026-11-23). Phase 1 trains no model, so using these questions for tuning is
allowed; phase 2 training must exclude them.

Selection (all fixed by SEED):
  1. Eligible: no passage of the question (supporting or distractor) appears in the test
     collection, no shared sub-question or identical question text with the test set.
  2. 1,400 questions, stratified by number of steps to match the test set (51.8% / 31.6% /
     16.6% for 2 / 3 / 4 steps), split 700 tuning / 700 held-out.
  3. The two halves share no sub-question and no supporting passage, so the held-out half
     is a real overfitting check.
  4. All 1,400 questions' passages are pooled into one shared collection, "musique_val".
"""
from __future__ import annotations

import json
import random

from .schema import Passage, Question, collection_stats, unique
from .sources import fetch

SEED = 20261123
PER_HALF = {2: 363, 3: 221, 4: 116}   # 700 per half, proportions of the MuSiQue test set
COLL = "musique_val"


def _hops(qid: str) -> int:
    return int(qid.split("hop")[0])


def _subs(q: dict) -> set:
    return {d["id"] for d in q["question_decomposition"]}


def _support(q: dict) -> set:
    return {(p["title"], p["paragraph_text"]) for p in q["paragraphs"] if p["is_supporting"]}


def _all_paras(q: dict) -> set:
    return {(p["title"], p["paragraph_text"]) for p in q["paragraphs"]}


def build():
    train_path = fetch("dgslibisey/MuSiQue", "musique_ans_v1.0_train.jsonl")
    train = [json.loads(line) for line in open(train_path, encoding="utf-8")]

    test = json.load(open(fetch("osunlp/HippoRAG_2", "musique.json"), encoding="utf-8"))
    test_corpus = json.load(open(fetch("osunlp/HippoRAG_2", "musique_corpus.json"), encoding="utf-8"))
    test_paras = {(c["title"], c["text"]) for c in test_corpus}
    test_subs = set().union(*(_subs(q) for q in test))
    test_text = {q["question"].strip().lower() for q in test}

    eligible = [q for q in train
                if q.get("answerable", True)
                and not (_all_paras(q) & test_paras)
                and not (_subs(q) & test_subs)
                and q["question"].strip().lower() not in test_text]

    rng = random.Random(SEED)
    rng.shuffle(eligible)
    halves = {"tune": [], "heldout": []}
    used_subs = {"tune": set(), "heldout": set()}
    used_sup = {"tune": set(), "heldout": set()}
    need = {h: dict(PER_HALF) for h in halves}
    skipped_conflict = 0
    for q in eligible:
        k = min(_hops(q["id"]), 4)
        s, sup = _subs(q), _support(q)
        allowed = [h for h in halves
                   if need[h][k] > 0
                   and not (s & used_subs[other(h)]) and not (sup & used_sup[other(h)])]
        if not allowed:
            if any(need[h][k] > 0 for h in halves):
                skipped_conflict += 1
            continue
        # fill the half that needs this step count most, ties broken by the shuffle order
        h = max(allowed, key=lambda h: need[h][k])
        halves[h].append(q)
        used_subs[h] |= s
        used_sup[h] |= sup
        need[h][k] -= 1
        if all(v == 0 for hh in halves for v in need[hh].values()):
            break
    short = {h: n for h in halves for n in [sum(need[h].values())] if n}
    if short:
        raise RuntimeError(f"could not fill validation halves: still need {short}")

    # shared collection: all passages of all selected questions, de-duplicated
    paras = unique([(p["title"], p["paragraph_text"])
                    for h in halves for q in halves[h] for p in q["paragraphs"]])
    passages = [Passage(id=f"p{i:06d}", title=t, text=x, collection=COLL,
                        source="musique_ans_v1.0_train.jsonl")
                for i, (t, x) in enumerate(paras)]
    pid = {(p.title, p.text): p.id for p in passages}

    out = {}
    for h, qs in halves.items():
        questions = [Question(
            id=q["id"], question=q["question"],
            gold_answers=unique([q["answer"], *q.get("answer_aliases", [])]),
            answer_type="short_phrase", collection=COLL,
            gold_passages=unique([pid[x] for x in
                                  [(p["title"], p["paragraph_text"]) for p in q["paragraphs"]
                                   if p["is_supporting"]]]),
            meta={"hops": _hops(q["id"]), "half": h}) for q in qs]
        out[f"musique_val_{h}"] = questions

    tune_ids = {q.id for q in out["musique_val_tune"]}
    held_ids = {q.id for q in out["musique_val_heldout"]}
    report = {
        "source": "dgslibisey/MuSiQue training split (official v1.0)",
        "seed": SEED,
        "train_questions": len(train),
        "eligible_after_test_separation": len(eligible),
        "skipped_to_keep_halves_separate": skipped_conflict,
        "tune_questions": len(tune_ids), "heldout_questions": len(held_ids),
        "halves_share_question_ids": len(tune_ids & held_ids),
        "halves_share_sub_questions": len(used_subs["tune"] & used_subs["heldout"]),
        "halves_share_supporting_passages": len(used_sup["tune"] & used_sup["heldout"]),
        "collection_passages_also_in_test_collection": len(set(paras) & test_paras),
        "sub_questions_shared_with_test": len((used_subs["tune"] | used_subs["heldout"]) & test_subs),
        "hops": {h: {k: sum(1 for q in out[f"musique_val_{h}"] if q.meta["hops"] == k)
                     for k in (2, 3, 4)} for h in halves},
        "collection": collection_stats(passages),
    }
    return passages, out, report


def other(h: str) -> str:
    return "heldout" if h == "tune" else "tune"

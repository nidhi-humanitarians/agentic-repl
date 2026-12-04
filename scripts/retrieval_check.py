"""How often does BM25 find the gold passages? MuSiQue tuning half only. No model calls.

    .venv/Scripts/python scripts/retrieval_check.py

Two query styles:
  question: the whole question is the query (plain one-shot retrieval).
  steps:    one query per single-step sub-question, with earlier answers filled in from
            MuSiQue's own decomposition. This uses gold information, so it is an estimate
            of how findable passages are if the agent breaks the question down perfectly.
            It is analysis only and is never available to any system.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.data import load  # noqa: E402
from arepl.data.schema import save_report  # noqa: E402
from arepl.data.sources import fetch  # noqa: E402
from arepl.index import load_or_build  # noqa: E402

KS = (1, 5, 10, 20, 50, 100)


def decompositions(ids: set[str]) -> dict:
    out = {}
    with open(fetch("dgslibisey/MuSiQue", "musique_ans_v1.0_train.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in ids:
                out[r["id"]] = r
    return out


def step_queries(row: dict) -> list[tuple[str, tuple[str, str]]]:
    """(query, (title, text) of the passage supporting that step)"""
    steps, paras = row["question_decomposition"], {p["idx"]: p for p in row["paragraphs"]}
    out = []
    for s in steps:
        q = re.sub(r"#(\d+)", lambda m: steps[int(m[1]) - 1]["answer"], s["question"])
        p = paras[s["paragraph_support_idx"]]
        out.append((q.replace(">>", " "), (p["title"], p["paragraph_text"])))
    return out


def rank(index, query, gold_id):
    for i, h in enumerate(index.search(query, max(KS)), 1):
        if h.passage.id == gold_id:
            return i
    return None


def summarize(rows: list[list]) -> dict:
    """rows: per question, the rank (or None) of each gold passage"""
    return {f"@{k}": {
        "passages_found": round(statistics.mean(
            statistics.mean(r is not None and r <= k for r in q) for q in rows), 3),
        "all_found": round(statistics.mean(
            all(r is not None and r <= k for r in q) for q in rows), 3)} for k in KS}


def main() -> int:
    colls, questions = load("musique_val_tune")
    passages = colls["musique_val"]
    t = time.time()
    index, built = load_or_build("musique_val", passages)
    print(f"{'built' if built else 'loaded'} {len(passages)} passages in {time.time() - t:.1f} s")
    raw = decompositions({q.id for q in questions})
    assert len(raw) == len(questions)
    by_key = {(p.title, p.text): p.id for p in passages}

    t = time.time()
    whole, steps, by_step, n_search = {}, {}, {}, 0
    for q in questions:
        hits = {h.passage.id: i for i, h in enumerate(index.search(q.question, max(KS)), 1)}
        whole[q.id] = [hits.get(g) for g in q.gold_passages]
        sq = step_queries(raw[q.id])
        steps[q.id] = [rank(index, text, by_key[key]) for text, key in sq]
        assert {by_key[key] for _, key in sq} == set(q.gold_passages), q.id
        for n, r in enumerate(steps[q.id], 1):
            by_step.setdefault(n, []).append([r])
        n_search += 1 + len(sq)
    ms = 1000 * (time.time() - t) / n_search

    report = {"dataset": "musique_val_tune", "questions": len(questions),
              "search_ms_mean": round(ms, 2), "question_query": {}, "step_queries": {},
              "step_queries_by_position": {n: summarize(v) for n, v in by_step.items()}}
    for name, ranks in (("question_query", whole), ("step_queries", steps)):
        for label, ok in [("all", lambda h: True)] + [(f"{n} steps", lambda h, n=n: h == n) for n in (2, 3, 4)]:
            report[name][label] = summarize([ranks[q.id] for q in questions if ok(q.meta["hops"])])
    save_report(ROOT / "logs" / "retrieval_check", report)

    print(f"mean search time {ms:.1f} ms over {n_search} searches")
    for name in ("question_query", "step_queries"):
        for label, v in report[name].items():
            print(f"{name:15s} {label:8s} " + "  ".join(
                f"@{k}: {v[f'@{k}']['passages_found']:.3f}/{v[f'@{k}']['all_found']:.3f}" for k in KS))
    for n, v in report["step_queries_by_position"].items():
        print(f"step {n} (n={len(by_step[n])}) " + "  ".join(f"@{k}: {v[f'@{k}']['passages_found']:.3f}" for k in KS))
    print("format: share of gold passages found / share of questions with ALL of them found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

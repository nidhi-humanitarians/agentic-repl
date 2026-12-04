"""Run the agent on a fixed random sample of a tuning set, then grade it.

    .venv/Scripts/python scripts/run_agent.py --n 3 --max-usd 0.10

The sample is nested: --n 20 contains the same first 3 questions as --n 3. Test sets and
the held-out half are refused on purpose.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.agent import AgentConfig, run_question  # noqa: E402
from arepl.data import load  # noqa: E402
from arepl.eval.judge import JudgeError, judge  # noqa: E402
from arepl.eval.numeric import is_correct  # noqa: E402
from arepl.eval.text import exact_match, f1  # noqa: E402
from arepl.index.bm25 import INDEX_DIR, fingerprint, load_or_build  # noqa: E402
from arepl.llm import Client, LLMError, RunBudget, RunBudgetExceeded  # noqa: E402

ALLOWED = ("musique_val_tune", "docfinqa_val")
SEED = 20261124


def pick(qs, n: int, fresh: bool, skip: int = 0) -> list:
    """The first n of a fixed shuffle. `fresh` leaves out the questions used while building:
    the first 20 of that shuffle and the 20 of the pipeline check. `skip` leaves out that many
    more from the start, for a later set that does not overlap."""
    qs = sorted(qs, key=lambda q: q.id)
    used = {q.id for q in random.Random(20261123).sample(qs, 20)}   # as in pipeline_check.py
    random.Random(SEED).shuffle(qs)
    if fresh:
        used |= {q.id for q in qs[:20]}
        qs = [q for q in qs if q.id not in used]
    return qs[skip:skip + n]


def grade(client, q, rec) -> dict:
    out = {"gold": q.gold_answers}
    if q.answer_type == "number":
        out["correct"], out["method"] = is_correct(rec["answer"], q.gold_answers), "numeric"
    else:
        v = judge(q.question, q.gold_answers, rec["answer"],
                  partial(client.complete, purpose="judge", question_id=q.id))
        out.update(correct=v.correct, method=v.method, prompt_version=v.prompt_version, judge_reply=v.raw_reply)
    out.update(f1=f1(rec["answer"], q.gold_answers), em=exact_match(rec["answer"], q.gold_answers))
    if q.gold_passages:
        gold, cited = set(q.gold_passages), set(rec["citations"])
        out["citation_recall"] = len(gold & cited) / len(gold)
        out["citation_precision"] = len(gold & cited) / len(cited) if cited else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=ALLOWED, default="musique_val_tune")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()
    cfg = AgentConfig()
    colls, qs = load(a.dataset)
    qs = pick(qs, a.n, a.fresh, a.skip)
    folders = {}
    for c in {q.collection for q in qs}:
        load_or_build(c, colls[c])
        folders[c] = INDEX_DIR / c / fingerprint(colls[c])
    by_id = {c: {p.id: p for p in colls[c]} for c in folders}
    out = ROOT / "logs" / f"agent_{a.dataset}_n{a.n}{'fresh' if a.fresh else ''}{f'_skip{a.skip}' if a.skip else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
    client = Client(RunBudget(a.max_usd), out / "calls.jsonl")

    def one(q):
        try:
            rec = run_question(client, q, by_id[q.collection], folders[q.collection], cfg)
            rec["hops"] = q.meta.get("hops")
            rec.update(grade(client, q, rec))
            return rec
        except RunBudgetExceeded as e:
            return {"id": q.id, "unfinished": str(e)}
        except (LLMError, JudgeError) as e:
            return {"id": q.id, "unfinished": f"grading failed: {e}"}

    with ThreadPoolExecutor(a.parallel) as pool:
        recs = list(pool.map(one, qs))
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    done = [r for r in recs if "unfinished" not in r]
    for r in recs:
        if "unfinished" in r:
            print("UNFINISHED", r)
    if not done:
        return 1
    calls = [json.loads(x) for x in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [c for c in calls if c["event"] == "call"]
    print(f"finished {len(done)}/{len(recs)}  correct {sum(r['correct'] for r in done)}  "
          f"mean F1 {statistics.mean(r['f1'] for r in done):.3f}  errors {sum(bool(r['error']) for r in done)}")
    if done[0].get("citation_recall") is not None:
        print(f"citation recall {statistics.mean(r['citation_recall'] for r in done):.2f}  "
              f"precision {statistics.mean(r['citation_precision'] for r in done):.2f}")
    print("stopped by", {s: sum(r["stop"] == s for r in done) for s in {r["stop"] for r in done}},
          " checks passed", sum(r["checks_passed"] for r in done))
    tok = sorted(r["tokens"] for r in done)
    print(f"tokens: median {statistics.median(tok):.0f}  max {tok[-1]}   steps: median "
          f"{statistics.median(r['steps_used'] for r in done)}   seconds: median "
          f"{statistics.median(r['seconds'] for r in done)}")
    for p in sorted({c["purpose"] for c in calls}):
        xs = [c for c in calls if c["purpose"] == p]
        print(f"  {p:8s} calls {len(xs):4d}  input {sum(c['input_tokens'] for c in xs):7d} (provider-cached "
              f"{sum(c['cached_tokens'] for c in xs)})  output {sum(c['output_tokens'] for c in xs):6d} (reasoning "
              f"{sum(c['reasoning_tokens'] for c in xs)})  ${sum(c['list_cost'] for c in xs):.4f}")
    system = sum(c["list_cost"] for c in calls if c["purpose"] != "judge")
    print(f"list cost per question ${system / len(done):.4f}   spent ${client.budget.spent:.4f} of ${a.max_usd}")
    print("saved to", out.relative_to(ROOT))
    return 0 if len(done) == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

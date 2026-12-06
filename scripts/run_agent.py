"""Run the agent on a fixed random sample of a tuning set, then grade it.

    .venv/Scripts/python scripts/run_agent.py --n 3 --max-usd 0.10

The sample is nested: --n 20 contains the same first 3 questions as --n 3.

The held-out half and the sealed test sets run only with --once, on every question, and only
once per system: a finished run is recorded in logs/once_runs.json and a second is refused.
--trial K runs the first K of them only to check that nothing crashes: no grading, no scores.

    .venv/Scripts/python scripts/run_agent.py --dataset lveval_test --once --trial 3 --max-usd 0.10
    .venv/Scripts/python scripts/run_agent.py --dataset lveval_test --once --max-usd 3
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
ONCE = ("musique_val_heldout", "musique_test", "hotpotqa_test", "lveval_test", "docfinqa_test")
ONCE_LOG = ROOT / "logs" / "once_runs.json"
SEED = 20261124


def once_runs() -> dict:
    return json.loads(ONCE_LOG.read_text(encoding="utf-8")) if ONCE_LOG.exists() else {}


def select(a, qs: list) -> list:
    """The questions to run, after the checks for the held-out and sealed sets."""
    if a.dataset not in ONCE:
        if a.once or a.trial:
            raise SystemExit("--once and --trial are only for " + ", ".join(ONCE))
        if a.n is None:
            raise SystemExit("--n is required")
        return pick(qs, a.n, a.fresh, a.skip)
    if not a.once:
        raise SystemExit(f"{a.dataset} runs only with --once (all questions, one time)")
    if a.n is not None or a.fresh or a.skip:
        raise SystemExit("--n, --fresh and --skip do not apply with --once")
    qs = sorted(qs, key=lambda q: q.id)
    if a.trial:
        return qs[:a.trial]
    done = [s for s in a.systems if f"{a.dataset}/{s}" in once_runs()]
    if done:
        raise SystemExit(f"already run once on {a.dataset}: {', '.join(done)} (see {ONCE_LOG.name})")
    return qs


def record_once(dataset: str, system: str, folder: Path, summary: dict) -> None:
    runs = once_runs()
    runs[f"{dataset}/{system}"] = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "log": folder.name, **summary}
    ONCE_LOG.write_text(json.dumps(runs, indent=1), encoding="utf-8")


def once_args(ap) -> None:
    ap.add_argument("--once", action="store_true", help="the one run on a held-out or sealed set")
    ap.add_argument("--trial", type=int, default=0, help="with --once: crash check on K questions, not graded")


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
    ap.add_argument("--dataset", choices=ALLOWED + ONCE, default="musique_val_tune")
    ap.add_argument("--n", type=int)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--version", type=int, choices=(1, 2), default=1,
                    help="2 adds guidance for number questions; 1 is the system behind the sealed results")
    once_args(ap)
    a = ap.parse_args()
    name = "agent" if a.version == 1 else f"agent_v{a.version}"
    a.systems = [name]
    cfg = AgentConfig(version=a.version)
    colls, qs = load(a.dataset)
    qs = select(a, qs)
    folders = {}
    for c in {q.collection for q in qs}:
        load_or_build(c, colls[c])
        folders[c] = INDEX_DIR / c / fingerprint(colls[c])
    by_id = {c: {p.id: p for p in colls[c]} for c in folders}
    tag = (f"trial{a.trial}" if a.trial else "once") if a.once else \
        f"n{a.n}{'fresh' if a.fresh else ''}{f'_skip{a.skip}' if a.skip else ''}"
    out = ROOT / "logs" / f"{name}_{a.dataset}_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    client = Client(RunBudget(a.max_usd), out / "calls.jsonl")

    def one(q):
        try:
            rec = run_question(client, q, by_id[q.collection], folders[q.collection], cfg)
            rec["hops"] = q.meta.get("hops")
            if not a.trial:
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
    if a.trial:      # crash check only: no scores, no answers
        print(f"trial: finished {len(done)}/{len(recs)}  errors {sum(bool(r['error']) for r in done)}  stopped by "
              f"{dict(__import__('collections').Counter(r['stop'] for r in done))}  failed code steps "
              f"{sum(1 for r in done for s in r['steps'] if s.get('code') and not s.get('ok'))}  tokens median "
              f"{statistics.median(r['tokens'] for r in done):.0f}  spent ${client.budget.spent:.4f}")
        for r in done:
            if r["error"]:
                print("  error:", r["id"], r["error"][:300])
        return 0 if len(done) == len(recs) and not any(r["error"] for r in done) else 1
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
    if a.once and len(done) == len(recs):
        record_once(a.dataset, name, out, {"questions": len(done), "correct": sum(r["correct"] for r in done)})
    return 0 if len(done) == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

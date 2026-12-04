"""Replay logged submissions through the current support check, to see what it would say.

    .venv/Scripts/python scripts/support_check.py --max-usd 0.10 logs/agent_... [logs/agent_...]

Tuning runs only. Gold passages are used only for the printout; the check never sees them.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.agent.support import SupportCheck  # noqa: E402
from arepl.data import load  # noqa: E402
from arepl.llm import Client, QuestionBudget, RunBudget  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--n", type=int, help="a fixed random sample of the submissions")
    ap.add_argument("--effort", help="reasoning effort to try")
    ap.add_argument("--attempt", type=int, default=0, help="another number asks for a fresh reply")
    a = ap.parse_args()
    colls, qs = load("musique_val_tune")
    by_id = {q.id: q for q in qs}
    cases = {}
    for run in a.runs:
        for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            for x in r.get("support_checks", []):
                cases.setdefault((r["id"], x["answer"], tuple(sorted(x["ids"]))), (x, r["correct"]))
    if a.n:
        keys = sorted(cases)
        random.Random(1).shuffle(keys)
        cases = {k: cases[k] for k in keys[:a.n]}
    params = {"reasoning_effort": a.effort} if a.effort else {}
    out = ROOT / "logs" / f"support_check_{time.strftime('%Y%m%d_%H%M%S')}"
    client = Client(RunBudget(a.max_usd), out / "calls.jsonl")

    def one(item):
        (qid, answer, _), (x, correct) = item
        q = by_id[qid]
        check = SupportCheck(client, q.question, qid, {p.id: p for p in colls[q.collection] if p.id in x["ids"]},
                             QuestionBudget(), a.attempt, **params)
        check(answer, x["ids"])
        return q, x, correct, check.log[0]

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(one, cases.items()))
    for n, (q, x, correct, new) in enumerate(rows, 1):
        uncited = [p for p in q.gold_passages if p not in x["ids"]]
        print(f"\n{n}. {q.question}\n   {x['answer']} {x['ids']}  final answer correct={correct} uncited gold={uncited}"
              f"\n   before={x['supported']} now={new['supported']} {new.get('error', '')}")
        for f in new.get("facts", []):
            print(f"     {'ok ' if f['found'] else 'NO '} {f['fact']} | {f['id']} | {f['quote']}")
    full = [r for r in rows if set(r[0].gold_passages) <= set(r[1]["ids"])]
    part = [r for r in rows if r not in full]
    for name, rs in (("all gold cited", full), ("some gold uncited", part)):
        print(f"{name}: {len(rs)}  passed before {sum(r[1]['supported'] is True for r in rs)}  "
              f"now {sum(r[3]['supported'] is True for r in rs)}  unreadable {sum(r[3]['supported'] is None for r in rs)}")
    same = sum(r[1]["supported"] == r[3]["supported"] for r in rows)
    print(f"same decision {same}/{len(rows)}")
    calls = [json.loads(x) for x in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [c for c in calls if c["event"] == "call"]
    print(f"per check: reasoning {sum(c['reasoning_tokens'] for c in calls) / len(rows):.0f} tokens, "
          f"${sum(c['list_cost'] for c in calls) / len(rows):.5f}")
    print(f"spent ${client.budget.spent:.4f}")


if __name__ == "__main__":
    main()

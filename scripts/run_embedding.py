"""Embedding retrieval on the same tuning questions as run_agent.py.

    .venv/Scripts/python scripts/run_embedding.py --n 200 --fresh --max-usd 0.60
    .venv/Scripts/python scripts/run_embedding.py --retrieval-only     (free: no model calls)

--support also asks whether the 5 retrieved passages would support the answer. This system
gives no citations, so that is a generous version of the check.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_agent import grade, pick  # noqa: E402
from arepl.agent.support import SupportCheck  # noqa: E402
from arepl.baselines.embedding import MAX_TOKENS, TOP_K, build_messages, extract_answer  # noqa: E402
from arepl.data import DATA_DIR, load  # noqa: E402
from arepl.eval.judge import JudgeError  # noqa: E402
from arepl.index.bm25 import load_or_build  # noqa: E402
from arepl.index.dense import DenseIndex  # noqa: E402
from arepl.llm import DEEPSEEK, Client, LLMError, QuestionBudget, RunBudget  # noqa: E402
from arepl.repl.tools import is_dont_know  # noqa: E402


def retrieval_table(index: DenseIndex, passages, qs) -> None:
    bm25, _ = load_or_build(passages[0].collection, passages)
    print(f"gold passages found, {len(qs)} questions (share found / share of questions with all found)")
    for k in (5, 10, 20):
        for name, get in (("embedding", lambda q: index.search(q, k)), ("keyword", lambda q: bm25.search(q.question, k))):
            found = [len({h.passage.id for h in get(q)} & set(q.gold_passages)) / len(q.gold_passages) for q in qs]
            print(f"  top {k:2d} {name:9s} {statistics.mean(found):.2f} / {sum(f == 1 for f in found) / len(found):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=DATA_DIR / "embeddings" / "musique_val_tune_nvembed.npz")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--support", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--max-usd", type=float, default=0.0)
    a = ap.parse_args()
    colls, qs = load("musique_val_tune")
    (_, passages), = colls.items()
    index = DenseIndex.load(a.vectors, passages)
    qs = pick(qs, a.n, a.fresh)
    retrieval_table(index, passages, qs)
    if a.retrieval_only:
        return 0
    by_id = {p.id: p for p in passages}
    out = ROOT / "logs" / f"embedding_musique_val_tune_n{a.n}{'fresh' if a.fresh else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
    client = Client(RunBudget(a.max_usd), out / "calls.jsonl")

    def one(q):
        rec = {"system": "embedding", "id": q.id, "question": q.question, "hops": q.meta.get("hops")}
        try:
            shown = [h.passage for h in index.search(q, TOP_K)]
            r = client.call(DEEPSEEK, build_messages(q.question, shown), purpose="embedding", question_id=q.id,
                            max_tokens=MAX_TOKENS, temperature=0)
            answer = extract_answer(r.text) if r.finish_reason == "stop" else ""
            rec.update(answer=answer, citations=[p.id for p in shown], tokens=r.tokens, list_cost=r.list_cost,
                       finish_reason=r.finish_reason, supported=False, support_checks=[])
            if a.support and answer and not is_dont_know(answer):
                check = SupportCheck(client, q.question, q.id, by_id, QuestionBudget())
                rec.update(supported=check(answer, rec["citations"]) is None and check.log[0]["supported"] is True,
                           support_checks=check.log)
            rec.update(grade(client, q, rec))
        except (LLMError, JudgeError) as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        return rec

    with ThreadPoolExecutor(3) as pool:
        recs = list(pool.map(one, qs))
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    rs = [r for r in recs if "error" not in r]
    for r in recs:
        if "error" in r:
            print("ERROR", r)
    if rs:
        print(f"finished {len(rs)}/{len(recs)}  correct {sum(r['correct'] for r in rs)}  F1 {statistics.mean(r['f1'] for r in rs):.3f}  "
              f"EM {sum(r['em'] for r in rs):.0f}  tokens mean {statistics.mean(r['tokens'] for r in rs):.0f}  list cost per question "
              f"${statistics.mean(r['list_cost'] for r in rs):.5f}  cut off {sum(r['finish_reason'] != 'stop' for r in rs)}")
        for h in sorted({r["hops"] for r in rs}):
            x = [r for r in rs if r["hops"] == h]
            print(f"  {h} steps: {sum(r['correct'] for r in x)}/{len(x)}")
        if a.support:
            print("  correct, and supported by the 5 passages:", sum(r["correct"] and r["supported"] for r in rs))
    print(f"spent ${client.budget.spent:.4f}; saved to {out.relative_to(ROOT)}")
    return 0 if len(rs) == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

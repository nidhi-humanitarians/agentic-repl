"""Pipeline check: 20 MuSiQue tuning questions, no documents, DeepSeek answers, GLM grades.

    .venv/Scripts/python scripts/pipeline_check.py

This tests the client, scorers and judge together. Twenty questions say nothing reliable
about accuracy. It then repeats the whole run, which must come entirely from the cache.
Uses tuning questions only.
"""
from __future__ import annotations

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

from arepl.data import DATA_DIR  # noqa: E402
from arepl.data.schema import read_questions  # noqa: E402
from arepl.eval.judge import judge  # noqa: E402
from arepl.eval.text import exact_match, f1  # noqa: E402
from arepl.formats import FORMATS  # noqa: E402
from arepl.llm import DEEPSEEK, Client, LLMError, QuestionBudget, RunBudget  # noqa: E402

SEED, N, MAX_USD = 20261123, 20, 0.05
# A guess is required, so this doesn't understate what the model remembers.
SYSTEM = ("Answer the question from your own knowledge. No documents are provided. "
          "Always give your best guess. Reply with only the answer.")


def answer_one(client: Client, q) -> dict:
    b = QuestionBudget()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{q.question}\n\n{FORMATS[q.answer_type]}"}]
    r = client.call(DEEPSEEK, messages, purpose="answer", question_id=q.id, question_budget=b,
                    max_tokens=4000, temperature=0)
    # a truncated or empty reply is a failure, graded as wrong
    pred = r.text.strip() if r.finish_reason == "stop" else ""
    v = judge(q.question, q.gold_answers, pred,
              partial(client.complete, purpose="judge", question_id=q.id))
    return {"id": q.id, "hops": q.meta["hops"], "question": q.question, "gold": q.gold_answers,
            "prediction": pred, "finish_reason": r.finish_reason, "correct": v.correct,
            "method": v.method, "prompt_version": v.prompt_version, "judge_reply": v.raw_reply,
            "f1": f1(pred, q.gold_answers), "em": exact_match(pred, q.gold_answers),
            "tokens": b.used, "reasoning_tokens": r.reasoning_tokens, "seconds": r.seconds}


def run(questions, log_path: Path):
    client = Client(RunBudget(MAX_USD), log_path)

    def safe(q):
        try:
            return answer_one(client, q)
        except LLMError as e:  # reported, never dropped
            return {"id": q.id, "error": f"{type(e).__name__}: {e}"}
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(safe, questions))
    return rows, client


def main() -> int:
    pool = sorted(read_questions(DATA_DIR / "musique_val_tune"), key=lambda q: q.id)
    questions = random.Random(SEED).sample(pool, N)
    out = ROOT / "logs" / time.strftime("pipeline_check_%Y%m%d_%H%M%S")
    rows, c1 = run(questions, out / "calls.jsonl")
    (out / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    for r in errors:
        print("ERROR", r)
    if not ok:
        return 1
    log = [json.loads(x) for x in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [x for x in log if x["event"] == "call"]
    by = {p: [x for x in calls if x["purpose"] == p] for p in ("answer", "judge")}
    print(f"questions {len(rows)}  errors {len(errors)}  retries {sum(x['event'] == 'retry' for x in log)}")
    print("graded by", {m: sum(r["method"] == m for r in ok) for m in ("exact_match", "empty", "judge")})
    print(f"judged correct {sum(r['correct'] for r in ok)}/{len(ok)}  "
          f"mean F1 {statistics.mean(r['f1'] for r in ok):.3f}  EM {statistics.mean(r['em'] for r in ok):.3f}")
    for p, xs in by.items():
        if xs:
            toks = [x["input_tokens"] + x["output_tokens"] for x in xs]
            print(f"{p}: calls {len(xs)}  from cache {sum(x['from_cache'] for x in xs)}  tokens mean "
                  f"{statistics.mean(toks):.0f} max {max(toks)}  reasoning mean "
                  f"{statistics.mean(x['reasoning_tokens'] for x in xs):.0f}  list cost "
                  f"${sum(x['list_cost'] for x in xs):.5f}  median s "
                  f"{statistics.median(x['seconds'] for x in xs):.2f}")
    print(f"spent this run ${c1.budget.spent:.5f} of ${MAX_USD}")

    rows2, c2 = run(questions, out / "calls_rerun.jsonl")
    print(f"rerun: spent ${c2.budget.spent:.5f}, identical results {rows2 == rows}")
    print("saved to", out.relative_to(ROOT))
    return 0 if not errors and rows2 == rows and c2.budget.spent == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The agent loop for one question."""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from ..data.schema import Passage, Question
from ..formats import FORMATS
from ..llm import (DEEPSEEK, Client, LLMError, QuestionBudget, RunBudgetExceeded, TokenCapReached)
from ..repl import Session, SessionError
from ..repl.tools import Submission, Toolbox
from . import prompts
from .native import is_native, to_python
from .support import SupportCheck

_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEEPSEEK
    max_steps: int = 15
    token_cap: int | None = 300_000      # emergency cap until calibration
    max_seconds: float = 600
    max_output_tokens: int = 8000
    history_chars: int = 60_000          # older outputs are shortened beyond this
    shortened_output: int = 300
    max_same_code: int = 3
    temperature: float = 0
    attempt: int = 0                     # a different number gives an independent run
    version: int = 1                     # 2 adds guidance for number questions only; 1 is the sealed system


def first_block(text: str) -> tuple[str | None, str, bool]:
    """(code, the reply up to the end of the first block, whether more blocks followed).
    Anything after the block is dropped, since models sometimes invent the output."""
    m = _BLOCK.search(text)
    if not m or not m[1].strip():
        return None, text, False
    return m[1].strip(), text[:m.end()], bool(_BLOCK.search(text, m.end()))


def shorten_history(messages: list[dict], limit: int, keep: int) -> None:
    """Shorten the oldest session outputs until the history fits. The system prompt, the
    question and the latest output are never touched."""
    total = sum(len(m["content"]) for m in messages)
    for m in messages[2:-1]:
        if total <= limit:
            return
        if m["role"] == "user" and len(m["content"]) > keep + 60:
            short = m["content"][:keep] + "\n[older output shortened]"
            total -= len(m["content"]) - len(short)
            m["content"] = short


def parse_final(text: str) -> tuple[str, list[str]]:
    a = re.search(r"^\s*\**ANSWER:?\**:?\s*(.*)$", text, re.MULTILINE | re.IGNORECASE)
    c = re.search(r"^\s*\**CITATIONS:?\**:?\s*(.*)$", text, re.MULTILINE | re.IGNORECASE)
    return (a[1].strip() if a else ""), re.findall(r"p\d{6}", c[1] if c else "")


def run_question(client: Client, q: Question, passages: dict[str, Passage], index_folder: Path,
                 cfg: AgentConfig = AgentConfig()) -> dict:
    """Never raises for a failed question: the failure is in the record. RunBudgetExceeded
    does propagate, because it stops the whole run."""
    started = time.monotonic()
    budget = QuestionBudget(cfg.token_cap)
    support = SupportCheck(client, q.question, q.id, passages, budget, cfg.attempt)
    box = Toolbox(client, q.id, q.answer_type, set(passages), budget, support_check=support,
                  attempt=cfg.attempt)
    numeric_v2 = cfg.version >= 2 and q.answer_type == "number"
    system = prompts.SYSTEM + (prompts.NUMBER_GUIDE if numeric_v2 else "")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {q.question}\n{FORMATS[q.answer_type]}\n\n[Step 1/{cfg.max_steps}]"}]
    steps: list[dict] = []
    stop, error, warned, seen, session = "", "", False, Counter(), None
    try:
        session = Session(index_folder, box.handlers())
        for n in range(1, cfg.max_steps + 1):
            if time.monotonic() - started > cfg.max_seconds:
                stop = "time"
                break
            try:
                r = client.call(cfg.model, messages, purpose="agent", question_id=q.id,
                                question_budget=budget, attempt=cfg.attempt,
                                max_tokens=cfg.max_output_tokens, temperature=cfg.temperature)
            except TokenCapReached:
                stop = "tokens"
                break
            code, kept, extra = first_block(r.text)
            native = code is None and r.finish_reason == "stop" and is_native(r.text)
            if native and (code := to_python(r.text)):
                kept = f"```python\n{code}\n```"     # the history shows the format we want
            step = {"step": n, "native": native, "reply": r.text, "reasoning": r.reasoning, "code": code,
                    "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
            if code is None or r.finish_reason != "stop":
                observation = prompts.CUT_OFF if r.finish_reason != "stop" else (
                    prompts.NATIVE_CALL if native else prompts.NO_CODE)
                kept = kept[:2000] or "(empty reply)"
            else:
                seen[code] += 1
                result = session.execute(code)
                observation = result.output + (prompts.EXTRA_BLOCKS if extra else "")
                step.update(ok=result.ok, output=result.full_output[:20_000], timed_out=result.timed_out,
                            restarted=result.restarted, seconds=round(result.seconds, 2), calls=result.calls)
            steps.append(step)
            if box.submission:
                stop = "submitted"
                break
            if code and seen[code] >= cfg.max_same_code:
                stop = "stuck"
                break
            note = f"\n\n[Step {n + 1}/{cfg.max_steps}]"
            if n + 1 == cfg.max_steps:
                note += prompts.LAST_STEP
            elif numeric_v2 and n + 1 == cfg.max_steps // 2 + 1:
                note += prompts.NUMBER_COMMIT
            if budget.warn and not warned:
                warned, note = True, note + prompts.BUDGET_WARNING
            messages += [{"role": "assistant", "content": kept}, {"role": "user", "content": observation + note}]
            shorten_history(messages, cfg.history_chars, cfg.shortened_output)
        else:
            stop = "steps"
        if not box.submission:
            _final_answer(client, q, box, session, messages, steps, budget, cfg)
    except RunBudgetExceeded:
        raise
    except (LLMError, SessionError) as e:
        stop, error = "error", f"{type(e).__name__}: {e}"
    finally:
        if session:
            session.close()
    sub = box.submission or Submission("", [], False, list(box.rejections))
    return {"id": q.id, "question": q.question, "answer": sub.answer, "citations": sub.citations,
            "checks_passed": sub.passed, "rejections": sub.rejections, "stop": stop, "error": error,
            "steps_used": len(steps), "subcalls": box.subcalls, "tokens": budget.used,
            "token_cap_reached": box.cap_reached or stop == "tokens",
            "subcall_cap_reached": box.subcall_cap_reached, "support_checks": support.log,
            "notes": session.notes if session else [], "seconds": round(time.monotonic() - started, 1),
            "config": asdict(cfg), "steps": steps}


def _final_answer(client, q, box, session, messages, steps, budget, cfg) -> None:
    """One last call without code. Counted, but not blocked by the token cap. Its answer is
    checked once and the result recorded, with no retry."""
    text = prompts.FINAL.format(notes=session._notes(), format=FORMATS[q.answer_type])
    messages = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + text}]
    r = client.call(cfg.model, messages, purpose="final", question_id=q.id, attempt=cfg.attempt,
                    max_tokens=cfg.max_output_tokens, temperature=cfg.temperature)
    budget.add(r.tokens)
    answer, ids = parse_final(r.text)
    problem, known = box.problem(answer, list(dict.fromkeys(ids)))
    box.submission = Submission(answer, known, problem is None, list(box.rejections))
    steps.append({"step": "final", "problem": problem, "reply": r.text, "reasoning": r.reasoning, "code": None,
                  "input_tokens": r.input_tokens, "output_tokens": r.output_tokens})

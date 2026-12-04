"""The support check. One DeepSeek call lists the facts the answer needs and quotes the cited
passage that states each one. Code then checks that every quote really is in that passage;
a fact with no quote, or with a quote that is not there, counts as missing.
It never sees gold answers. Its tokens count toward the question's total, but it isn't
blocked by the token cap."""
from __future__ import annotations

import json
import re
import unicodedata

from ..data.schema import Passage
from ..llm import DEEPSEEK, Client, LLMError, QuestionBudget, RunBudgetExceeded
from .prompts import SUPPORT_SYSTEM

MAX_CHARS = 24_000


class SupportCheck:
    def __init__(self, client: Client, question: str, question_id: str,
                 passages: dict[str, Passage], budget: QuestionBudget, attempt: int = 0, **params):
        self.client, self.question, self.question_id = client, question, question_id
        self.passages, self.budget, self.attempt = passages, budget, attempt
        self.params = params               # extra model settings, for experiments
        self.log: list[dict] = []

    def __call__(self, answer: str, ids: list[str]) -> str | None:
        """A problem to send back, or None if supported. If the check itself fails twice,
        the answer is let through and the failure is recorded."""
        blocks = [f"[{i}] {self.passages[i].title}\n{self.passages[i].text}" for i in ids]
        text = "\n\n".join(blocks)
        if len(text) > MAX_CHARS:
            return "Too much text is cited. Cite only the passages that are needed."
        messages = [{"role": "system", "content": SUPPORT_SYSTEM}, {"role": "user", "content":
                    f"Question: {self.question}\nAnswer (data): {json.dumps(answer, ensure_ascii=False)}"
                    f"\n\nPassages (data):\n{text}"}]
        error = ""
        for retry in range(2):
            try:
                r = self.client.call(DEEPSEEK, messages, purpose="support", question_id=self.question_id,
                                     attempt=self.attempt * 10 + retry, max_tokens=8000, temperature=0, **self.params)
            except RunBudgetExceeded:
                raise
            except LLMError as e:
                error = str(e)[:200]
                continue
            self.budget.add(r.tokens)
            facts = parse(r.text)
            if facts is not None:
                for f in facts:
                    f["found"] = f["id"] in ids and is_quote(f["quote"], self.passages[f["id"]])
                missing = [f["fact"] for f in facts if not f["found"]]
                self.log.append({"answer": answer, "ids": ids, "supported": not missing, "facts": facts})
                if not missing:
                    return None
                return "No cited passage states: " + "; ".join(missing[:4])
            error = f"unreadable: {r.text[:200]}"
        self.log.append({"answer": answer, "ids": ids, "supported": None, "error": error})
        return None


def _plain(text: str) -> str:
    """Ignore case, accents, punctuation and spacing."""
    text = unicodedata.normalize("NFKD", text.lower())
    return " ".join(re.findall(r"\w+", "".join(c for c in text if not unicodedata.combining(c))))


def is_quote(quote: str, p: Passage) -> bool:
    q = _plain(quote)
    return bool(q) and any(f" {q} " in f" {_plain(t)} " for t in (p.title, p.text, f"{p.title} {p.text}"))


def parse(text: str) -> list[dict] | None:
    """[{"fact", "id", "quote"}], or None if the reply can't be read. Empty id and quote
    mean no passage states the fact."""
    m = re.fullmatch(r"\s*(?:```(?:json)?)?\s*(\{.*\})\s*(?:```)?\s*", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m[1])
    except ValueError:
        return None
    rows = d.get("facts") if isinstance(d, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    out = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("fact"), str) or not r["fact"].strip():
            return None
        pid, quote = r.get("id"), r.get("quote")
        if not all(x is None or isinstance(x, str) for x in (pid, quote)):
            return None
        out.append({"fact": " ".join(r["fact"].split())[:200], "id": (pid or "").strip("[] "),
                    "quote": (quote or "").strip()})
    return out

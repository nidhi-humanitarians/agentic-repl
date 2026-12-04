"""Embedding retrieval with HippoRAG 2's answering setup, with DeepSeek as the model.

The template in hipporag_prompt.py is copied unchanged from HippoRAG (MIT license), as are the
message layout, the top 5 passages, temperature 0 and the answer extraction. One difference:
the output limit is 8,000 tokens instead of 2,048, because DeepSeek's hidden reasoning counts
toward it.
"""
from __future__ import annotations

from ..data.schema import Passage
from ..index.dense import passage_text
from .hipporag_prompt import prompt_template

TOP_K = 5
MAX_TOKENS = 8000


def build_messages(question: str, passages: list[Passage]) -> list[dict]:
    user = "".join(f"Wikipedia Title: {passage_text(p)}\n\n" for p in passages)
    user += "Question: " + question + "\nThought: "
    messages = [dict(m) for m in prompt_template]
    assert messages[-1]["content"] == "${prompt_user}"
    messages[-1]["content"] = user
    return messages


def extract_answer(reply: str) -> str:
    parts = reply.split("Answer:")
    return parts[1].strip() if len(parts) > 1 else reply

"""DeepSeek sometimes replies in its own tool-call format instead of a Python block.
This turns such a reply into the same calls in Python, or returns None when the calls are
broken, cut off, or not exactly one of our tools with valid arguments."""
from __future__ import annotations

import json
import re

# tool: (required arguments, optional arguments)
TOOLS = {"search": ({"query"}, {"k"}), "grep": ({"pattern"}, {"ids", "limit"}), "read": ({"id"}, set()),
         "show": ({"items"}, set()),
         "llm": ({"question", "text"}, set()), "llm_map": ({"question", "texts"}, set()),
         "note": ({"fact", "id"}, set()), "notes": (set(), set()), "submit": ({"answer", "ids"}, set())}

_OPEN, _CLOSE = "<​?｜DSML｜ ?", "<​?/｜DSML｜ ?"
_MARK = re.compile("<​?/?｜DSML｜")
_CALLS = re.compile(f"{_OPEN}calls>(.*){_CLOSE}calls>\\s*\\Z", re.DOTALL)
_INVOKE = re.compile(f'\\s*{_OPEN}invoke name="(\\w+)">(.*?){_CLOSE}invoke>\\s*', re.DOTALL)
_PARAM = re.compile(f'\\s*{_OPEN}parameter name="(\\w+)" string="(true|false)">(.*?){_CLOSE}parameter>\\s*',
                    re.DOTALL)


def is_native(text: str) -> bool:
    return bool(_MARK.search(text))


def _all(rx: re.Pattern, text: str) -> list[re.Match] | None:
    """Matches that cover the whole text, or None."""
    out, at = [], 0
    while at < len(text):
        m = rx.match(text, at)
        if not m:
            return None if text[at:].strip() else out
        out.append(m)
        at = m.end()
    return out


def _reject(_):
    raise ValueError


def to_python(text: str) -> str | None:
    block = _CALLS.search(text)
    invokes = _all(_INVOKE, block[1]) if block else None
    if not invokes:
        return None
    calls = []
    for inv in invokes:
        params = _all(_PARAM, inv[2])
        if inv[1] not in TOOLS or params is None:
            return None
        required, optional = TOOLS[inv[1]]
        args = {}
        for name, is_string, raw in (p.groups() for p in params):
            if name in args or _MARK.search(raw):
                return None
            try:
                args[name] = raw if is_string == "true" else json.loads(raw, parse_constant=_reject)
            except (ValueError, RecursionError):
                return None
        if not required <= set(args) <= required | optional:
            return None
        # repr of text and JSON values is always a plain Python literal, never code
        calls.append(f"{inv[1]}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
    if len(calls) == 1:
        return calls[0]
    return "\n".join(c if c.startswith("show(") else f"print({c})" for c in calls)

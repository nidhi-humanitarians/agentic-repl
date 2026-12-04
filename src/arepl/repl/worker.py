"""The process that runs the model's code. Started by session.py, one per question.

It holds the passages and the search index, but no API key, no question files and no gold
answers. Calls that need the harness (llm, llm_map, note, submit) are sent over a pipe.

Only libraries whose file access Python can see are loaded here (pyarrow is not one of
them: it opens files without triggering the hook). After loading, an audit hook blocks files, network, processes, threads, ctypes and the
registry, and imports are limited to a short list. This stops accidents and ordinary
misuse. It is not a security boundary against code written to break out of Python.
"""
import ast
import builtins
import io
import json
import os
import math
import random
import re
import sys
import threading
import time
import warnings
import _thread

# preloaded so that nothing needs the disk once the hook is on
import bisect, collections, datetime, decimal, difflib, fractions, functools, heapq  # noqa: E401
import itertools, operator, statistics, string, textwrap, unicodedata  # noqa: E401
import _strptime, locale  # noqa: E401,F401

ALLOWED = {"bisect", "collections", "datetime", "decimal", "difflib", "fractions", "functools",
           "heapq", "itertools", "json", "math", "operator", "random", "re", "statistics",
           "string", "textwrap", "unicodedata"}
BLOCKED_EVENTS = ("open", "os.", "subprocess.", "socket.", "ctypes.", "winreg.", "shutil.", "glob.",
                  "pathlib.", "webbrowser.", "http.", "urllib.", "msvcrt.", "_winapi.", "mmap.",
                  "sqlite3.", "tempfile.", "_thread.start", "ftplib.", "smtplib.", "code.__new__",
                  "import", "marshal.", "pickle.", "sys.addaudithook", "sys.settrace",
                  "sys.setprofile", "cpython.", "faulthandler.", "syslog.", "nt.", "fcntl.")
MAX_CAPTURE = 200_000
PASSAGE_CHARS = 400    # how much of a passage show() prints
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


class ToolError(Exception):
    """A tool refused the call; the message says why."""


class Passage:
    __slots__ = ("id", "title", "text", "score", "snippet", "query", "at")

    def __init__(self, id, title, text, score=None, snippet=None, query="", at=None):
        self.id, self.title, self.text, self.score, self.snippet = id, title, text, score, snippet
        self.query, self.at = query, at      # what found it, for show()

    @property
    def sentences(self):
        return [(f"{self.id}.s{i}", s) for i, s in enumerate(_SENT.split(self.text), 1)]

    def __repr__(self):
        body = self.snippet or " ".join(self.text.split())
        body = body if len(body) <= 110 else body[:107] + "..."
        score = f" ({self.score:.1f})" if self.score is not None else ""
        return f"{self.id}{score} | {self.title} | {body}"


class FullText(str):
    """What read() returns: the text, which also works like a passage."""

    def __new__(cls, value, p):
        self = super().__new__(cls, value)
        self.id, self.title, self.text, self.sentences = p.id, p.title, p.text, p.sentences
        self.score, self.query, self.at = None, "", None
        return self


def excerpt(p, tokenize, n=PASSAGE_CHARS):
    """(start, end) of the part of the text to show: from the sentence sharing the most words
    with the query (the title's words don't count), or from just before a grep match."""
    if len(p.text) <= n:
        return 0, len(p.text)
    if p.at is not None:
        start = p.at - 100
    else:
        words = set(tokenize(p.query)) - set(tokenize(p.title))
        starts = [0] + [m.end() for m in _SENT.finditer(p.text)]
        ends = starts[1:] + [len(p.text)]
        start = max(zip(starts, ends), key=lambda s: (len(words & set(tokenize(p.text[s[0]:s[1]]))), -s[0]))[0]
    start = max(0, min(start, len(p.text) - n))
    return start, start + n


class Results(list):
    total = None

    def __repr__(self):
        lines = [repr(p) for p in self]
        if self.total is not None and self.total > len(self):
            lines.append(f"[{len(self)} of {self.total} matches shown; narrow the pattern or raise limit]")
        return "\n".join(lines) or "[no results]"


class Capture(io.TextIOBase):
    """Keeps the start of very long output, so printing forever can't fill memory."""

    def __init__(self):
        self.parts, self.size, self.dropped = [], 0, 0

    def writable(self):
        return True

    def write(self, s):
        room = MAX_CAPTURE - self.size
        self.parts.append(s[:max(room, 0)])
        self.size += min(len(s), max(room, 0))
        self.dropped += max(len(s) - max(room, 0), 0)
        return len(s)

    def text(self):
        return "".join(self.parts) + (f"\n[{self.dropped} more characters]" if self.dropped else "")


class Watchdog:
    """Interrupts the main thread when a block runs too long. Paused while waiting for
    the harness, so model calls don't use up the code's time."""

    def __init__(self):
        self.lock, self.deadline, self.left = threading.Lock(), None, None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(0.05)
            with self.lock:
                if self.deadline is not None and time.monotonic() > self.deadline:
                    self.deadline = None
                    _thread.interrupt_main()

    def arm(self, seconds):
        with self.lock:
            self.deadline = time.monotonic() + seconds

    def disarm(self):
        with self.lock:
            self.deadline = None

    def pause(self):
        with self.lock:
            self.left = None if self.deadline is None else self.deadline - time.monotonic()
            self.deadline = None

    def resume(self):
        with self.lock:
            if self.left is not None:
                self.deadline = time.monotonic() + self.left


def main():
    inp = os.fdopen(os.dup(0), "r", encoding="utf-8", newline="\n")
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 0)
    os.dup2(devnull, 1)
    sys.stdin = sys.__stdin__ = io.StringIO("")

    def send(msg):
        out.write(json.dumps(msg) + "\n")
        out.flush()

    src, folder = sys.argv[1], sys.argv[2]
    sys.path.insert(0, src)
    from pathlib import Path
    from arepl.index import BM25Index
    from arepl.index.bm25 import tokenize
    index = BM25Index.load(Path(folder))
    passages = {p.id: p for p in index.passages}
    index.search("warm up")
    watchdog, calls = Watchdog(), []

    def rpc(name, *args):
        watchdog.pause()
        try:
            send({"type": "rpc", "name": name, "args": args})
            reply = json.loads(inp.readline())
        finally:
            watchdog.resume()
        if "error" in reply:
            raise ToolError(reply["error"])
        return reply["value"]

    def get(pid):
        base = str(pid).split(".s")[0]
        if base not in passages:
            raise ToolError(f"no passage with ID {pid!r}")
        return passages[base]

    def view(p, score=None, snippet=None, query="", at=None):
        return Passage(p.id, p.title, p.text, score, snippet, query, at)

    def record(tool, args, ids):
        if len(calls) < 1000:
            calls.append({"tool": tool, "args": args, "n": len(ids), "ids": ids[:20]})

    def search(query, k=10):
        """Ranked keyword search. Returns passages with .id .title .text .sentences .score"""
        hits = index.search(str(query), min(int(k), 100))
        record("search", [str(query)[:300], int(k)], [h.passage.id for h in hits])
        return Results(view(h.passage, h.score, query=str(query)) for h in hits)

    def grep(pattern, ids=None, limit=20):
        """Regular-expression match (ignores case) over titles and text."""
        try:
            rx = re.compile(str(pattern), re.IGNORECASE)
        except re.error as e:
            raise ToolError(f"bad pattern: {e}") from None
        pool = index.passages if ids is None else [get(getattr(i, "id", i)) for i in ids]
        found, total = Results(), 0
        for p in pool:
            m = rx.search(p.text)
            if m or rx.search(p.title):
                total += 1
                if len(found) < int(limit):
                    a = max(m.start() - 40, 0) if m else 0
                    found.append(view(p, snippet=" ".join(p.text[a:a + 110].split()),
                                      at=m.start() if m else None))
        found.total = total
        record("grep", [str(pattern)[:300]], [p.id for p in found])
        return found

    def read(id):
        """Full text of one passage, or of one sentence (p000012.s3)."""
        pid = str(getattr(id, "id", id))
        p = get(pid)
        record("read", [pid], [p.id])
        if ".s" in pid:
            for sid, s in view(p).sentences:
                if sid == pid:
                    return s
            raise ToolError(f"no sentence with ID {pid!r}")
        return FullText(f"{p.title}\n{p.text}" if p.title else p.text, view(p))

    # show(): parts already seen, and parts printed in this step with their place in the output
    seen, printed, told, cap, limit = {}, [], set(), Capture(), 0

    def is_seen(pid, start, end):
        parts = seen.get(pid, []) + [(a, b) for q, a, b, _, _ in printed if q == pid]
        return any(a <= start and end <= b for a, b in parts)

    def show(items):
        """Print passages. Parts already shown are not printed again."""
        items = [items] if isinstance(items, str) or hasattr(items, "id") else list(items)
        no_room, again = [], []
        for item in items:
            if isinstance(item, FullText):
                print(item)
                continue
            p = item if hasattr(item, "id") else view(get(item))
            start, end = excerpt(p, tokenize)
            if is_seen(p.id, start, end):
                if p.id not in told and p.id not in again and not any(x[0] == p.id for x in printed):
                    again.append(p.id)
                continue
            body = " ".join(p.text[start:end].split())
            body = ("..." if start else "") + body + ("..." if end < len(p.text) else "")
            line = f"{p.id} | {p.title} | {body}"
            if cap.size + len(line) > limit - 250 and cap.size:
                no_room.append(p)
                continue
            at = cap.size
            print(line)
            printed.append((p.id, start, end, at, cap.size))
        if again:
            told.update(again)
            print("[shown earlier: " + "; ".join(f"{i} {passages[i].title[:40]}" for i in again) + "]")
        if no_room:
            names = "; ".join(f"{p.id} {p.title[:40]}" for p in no_room[:4])
            more = f" and {len(no_room) - 4} more" if len(no_room) > 4 else ""
            print(f"[no room left in this output for {names}{more}]")

    def remember(total, limit):
        """After a step: keep the parts that the model really sees (long output loses its middle)."""
        for pid, start, end, a, b in printed:
            if total <= limit or b <= int(limit * 0.7) or a >= total - int(limit * 0.3):
                seen.setdefault(pid, []).append((start, end))
        printed.clear()

    def llm(question, text):
        """Ask one question about one piece of text."""
        return rpc("llm", str(question), str(getattr(text, "text", text)))

    def llm_map(question, texts):
        """Ask the same question about many texts, in parallel. Returns a list."""
        return rpc("llm_map", str(question), [str(getattr(t, "text", t)) for t in texts])

    def note(fact, id):
        """Record a confirmed fact and the passage it came from."""
        pid = str(getattr(id, "id", id))
        get(pid)
        return rpc("note", str(fact), pid)

    def notes():
        """Every recorded note."""
        return rpc("notes")

    def submit(answer, ids):
        """Hand in the answer with the IDs of the passages that support it."""
        ids = [ids] if isinstance(ids, str) or hasattr(ids, "id") else list(ids)
        return rpc("submit", str(answer), [str(getattr(i, "id", i)) for i in ids])

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in ALLOWED:
            raise ImportError(f"import of {name!r} is not allowed; available: {', '.join(sorted(ALLOWED))}")
        return builtins.__import__(name, globals, locals, fromlist, level)

    safe = {k: v for k, v in vars(builtins).items()
            if k not in {"open", "input", "exec", "eval", "compile", "breakpoint", "exit", "quit",
                         "help", "copyright", "credits", "license"}}
    safe["__import__"] = safe_import
    ns = {"__builtins__": safe, "__name__": "session", "re": re, "json": json, "math": math}
    ns.update((pid, pid) for pid in passages)  # an ID written without quotes still works
    tools = {f.__name__: f for f in (search, grep, read, show, llm, llm_map, note, notes, submit)}

    def describe(e, code):
        """The error and the line of the model's own code it came from."""
        line, tb = None, e.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_filename == "<code>":
                line = tb.tb_lineno
            tb = tb.tb_next
        if isinstance(e, SyntaxError):
            line = e.lineno
        src_lines = code.splitlines()
        where = ""
        if line and 0 < line <= len(src_lines):
            where = f"line {line}: {src_lines[line - 1].strip()[:200]}\n"
        try:
            message = str(e)
        except Exception:
            message = "(no message)"
        return f"{where}{type(e).__name__}: {message[:1000]}"

    def run(code, timeout, max_output):
        nonlocal cap, limit
        cap, limit, error, timed_out = Capture(), max_output, None, False
        printed.clear()
        told.clear()
        calls.clear()
        ns.update(tools)  # a tool overwritten by a variable comes back in the next step
        real = sys.stdout, sys.stderr
        try:
            try:
                tree = ast.parse(code, "<code>")
                last = tree.body[-1] if tree.body else None
                echo = None
                if isinstance(last, ast.Expr):  # show the last expression, as a REPL does
                    echo = compile(ast.Expression(tree.body.pop().value), "<code>", "eval")
                body = compile(tree, "<code>", "exec")
                sys.stdout = sys.stderr = cap
                watchdog.arm(timeout)
                try:
                    exec(body, ns)
                    if echo is not None:
                        value = eval(echo, ns)
                        if value is not None:
                            print(value if isinstance(value, str) else repr(value))
                finally:
                    watchdog.disarm()
            except KeyboardInterrupt:
                timed_out, error = True, f"stopped: the code ran longer than {timeout:g} seconds"
            except BaseException as e:
                error = describe(e, code)
        except KeyboardInterrupt:  # arrived while handling something else
            timed_out, error = True, f"stopped: the code ran longer than {timeout:g} seconds"
        finally:
            watchdog.disarm()
            sys.stdout, sys.stderr = real
        remember(len(f"{cap.text().rstrip()}\n{error}" if error else cap.text().rstrip()), max_output)
        return {"type": "result", "output": cap.text(), "error": error, "timed_out": timed_out,
                "calls": list(calls)}

    if "pyarrow" in sys.modules:
        raise RuntimeError("pyarrow must not be loaded in the worker")
    warnings.simplefilter("ignore")
    random.seed(0)
    sys.setrecursionlimit(1000)

    def hook(event, args):
        if event.startswith(BLOCKED_EVENTS) and not (event == "import" and args and args[0] in ALLOWED):
            raise PermissionError(f"not allowed in this session: {event}")
    sys.addaudithook(hook)
    send({"type": "ready", "passages": len(passages)})
    while True:
        line = inp.readline()
        if not line:
            return
        msg = json.loads(line)
        send(run(msg["code"], msg["timeout"], msg["limit"]))


if __name__ == "__main__":
    main()

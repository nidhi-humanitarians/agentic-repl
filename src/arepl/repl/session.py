"""The harness side of the REPL: starts the worker, runs code in it, answers its requests.

Variables persist between steps. Code that runs too long is interrupted and the variables
survive; if the interrupt doesn't work, the worker is killed and restarted with empty
variables (notes are kept here, so they survive too).
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

SRC = Path(__file__).resolve().parents[2]
OUTPUT_LIMIT = 3000
CODE_TIMEOUT = 30.0


class ToolError(Exception):
    """Shown to the model as an ordinary error."""


class SessionError(RuntimeError):
    """The worker itself failed; not the model's fault."""


@dataclass
class ExecResult:
    output: str                 # what the model sees
    ok: bool
    timed_out: bool = False
    restarted: bool = False
    seconds: float = 0.0
    truncated: bool = False
    full_output: str = ""       # for the logs
    calls: list[dict] = field(default_factory=list)


def truncate(text: str, limit: int = OUTPUT_LIMIT) -> str:
    """Keep the start and the end, since errors come last."""
    if len(text) <= limit:
        return text
    head, tail = int(limit * 0.7), int(limit * 0.3)
    return f"{text[:head]}\n[... {len(text) - head - tail} characters left out; print less ...]\n{text[-tail:]}"


class Session:
    def __init__(self, index_folder: Path, handlers: dict[str, Callable] | None = None,
                 code_timeout: float = CODE_TIMEOUT, grace: float = 5.0, start_timeout: float = 60.0):
        self.index_folder, self.handlers = Path(index_folder), dict(handlers or {})
        self.code_timeout, self.grace, self.start_timeout = code_timeout, grace, start_timeout
        self.notes: list[tuple[str, str]] = []
        self.handlers.setdefault("note", self._note)
        self.handlers.setdefault("notes", self._notes)
        self._dir = tempfile.TemporaryDirectory(prefix="arepl-", ignore_cleanup_errors=True)
        self._proc: subprocess.Popen | None = None
        self._start()

    # --- notes --------------------------------------------------------------------

    def _note(self, fact: str, pid: str) -> str:
        self.notes.append((fact, pid))
        return "noted"

    def _notes(self) -> str:
        return "\n".join(f"- {f} [{p}]" for f, p in self.notes) or "[no notes yet]"

    # --- worker process -------------------------------------------------------------

    def _start(self) -> None:
        # a minimal environment: the API key must not reach this process
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH") if k in os.environ}
        env.update(PYTHONHASHSEED="0", PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        self._err = open(Path(self._dir.name) / "stderr.txt", "wb")
        self._proc = subprocess.Popen(
            [sys.executable, "-P", "-s", "-B", str(Path(__file__).with_name("worker.py")),
             str(SRC), str(self.index_folder.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, cwd=self._dir.name, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._reader, args=(self._proc, self._q), daemon=True).start()
        msg = self._get(time.monotonic() + self.start_timeout)
        if not msg or msg.get("type") != "ready":
            self._kill()
            detail = (Path(self._dir.name) / "stderr.txt").read_text("utf-8", "replace")[-800:]
            raise SessionError(f"the worker did not start: {detail}")

    @staticmethod
    def _reader(proc, q) -> None:
        for line in proc.stdout:
            try:
                q.put(json.loads(line))
            except ValueError:
                q.put({"type": "garbage"})
        q.put(None)

    def _get(self, deadline: float):
        """Next message; None if the worker exited; {"type": "late"} if time ran out."""
        try:
            return self._q.get(timeout=max(deadline - time.monotonic(), 0.001))
        except queue.Empty:
            return {"type": "late"}

    def _write(self, msg: dict) -> None:
        try:
            self._proc.stdin.write((json.dumps(msg) + "\n").encode())
            self._proc.stdin.flush()
        except OSError:
            pass  # the worker died; the next read reports it

    def _kill(self) -> None:
        if self._proc:
            self._proc.kill()
            self._proc.wait()
            for f in (self._proc.stdin, self._proc.stdout, self._err):
                try:
                    f.close()
                except (OSError, ValueError):
                    pass
            self._proc = None

    def close(self) -> None:
        self._kill()
        self._dir.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- running code ---------------------------------------------------------------

    def execute(self, code: str) -> ExecResult:
        if self._proc is None:
            raise SessionError("the session is closed")
        started = time.monotonic()
        self._write({"code": code, "timeout": self.code_timeout, "limit": OUTPUT_LIMIT})
        deadline = started + self.code_timeout + self.grace
        while True:
            msg = self._get(deadline)
            kind = msg.get("type") if msg else None
            if kind == "rpc":
                t = time.monotonic()
                try:
                    reply = self._answer(msg)
                except BaseException:  # a harness failure: never leave the worker running
                    self.close()
                    raise
                self._write(reply)
                deadline += time.monotonic() - t  # model calls don't use up the code's time
            elif kind == "result":
                return self._result(msg, time.monotonic() - started)
            else:
                why = ("the code ran too long and could not be interrupted" if kind == "late"
                       else "the session crashed")
                self._kill()
                self._start()
                text = f"[{why}. The session was restarted: variables are gone, notes are kept.]"
                return ExecResult(text, False, timed_out=kind == "late", restarted=True,
                                  seconds=time.monotonic() - started, full_output=text)

    def _answer(self, msg: dict) -> dict:
        handler = self.handlers.get(msg.get("name"))
        if handler is None:
            return {"error": f"{msg.get('name')} is not available"}
        try:
            return {"value": handler(*msg.get("args", []))}
        except ToolError as e:
            return {"error": str(e)}

    @staticmethod
    def _result(msg: dict, seconds: float) -> ExecResult:
        full = msg["output"].rstrip()
        if msg["error"]:
            full = f"{full}\n{msg['error']}".strip()
        shown = truncate(full) or "[no output]"
        return ExecResult(shown, msg["error"] is None, msg["timed_out"], False, seconds,
                          len(full) > OUTPUT_LIMIT, full, msg["calls"])

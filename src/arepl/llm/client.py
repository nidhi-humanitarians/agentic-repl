"""The one place every model call goes through.

It loads the API key, counts tokens, retries temporary errors, caches replies, writes a
log line per call, and enforces two limits:
  - RunBudget: dollars for a whole run. Each call reserves its worst-case cost before it
    is sent, so calls running at the same time can't overshoot the limit together.
  - QuestionBudget: the hidden token cap for one question. Cached calls count against it
    too, so a rerun behaves like the first run.

The key is never logged, cached, or put in error messages.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
DEEPSEEK = "deepseek-ai/deepseek-v41-flash-1017"
GLM = "z-ai/glm-5.3-flash"

# Dollars per token, Particle standard tier, read from its /models list on PRICES_DATE.
PRICES_DATE = "2026-11-23"
PRICES = {DEEPSEEK: {"input": 0.25e-6, "cached": 0.03e-6, "output": 1.0e-6},
          GLM: {"input": 0.12e-6, "cached": 0.03e-6, "output": 0.4e-6}}

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class RunBudgetExceeded(LLMError):
    pass


class TokenCapReached(LLMError):
    pass


def load_settings(path: Path = ROOT / ".env") -> tuple[str, str]:
    """(base URL, API key). Environment variables win over .env."""
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    base = (os.environ.get("PARTICLE_BASE_URL") or env.get("PARTICLE_BASE_URL")
            or "https://api.particle.ai/v1")
    key = os.environ.get("PARTICLE_API_KEY") or env.get("PARTICLE_API_KEY")
    if not key:
        raise LLMError("PARTICLE_API_KEY is not set")
    return base, key


def cost_usd(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    p = PRICES[model]
    return ((input_tokens - cached_tokens) * p["input"] + cached_tokens * p["cached"]
            + output_tokens * p["output"])


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    input_tokens: int
    cached_tokens: int      # input tokens the provider served from its own prompt cache
    output_tokens: int      # includes reasoning tokens
    reasoning_tokens: int
    finish_reason: str
    list_cost: float        # at list price, whether or not our cache served it
    seconds: float          # of the original call
    from_cache: bool = False
    reasoning: str = ""     # the model's separate reasoning text: logged, never sent back

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class RunBudget:
    max_usd: float
    spent: float = 0.0
    reserved: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reserve(self, usd: float) -> None:
        with self._lock:
            if self.spent + self.reserved + usd > self.max_usd:
                raise RunBudgetExceeded(
                    f"spent ${self.spent:.4f}, reserved ${self.reserved:.4f}; the next call "
                    f"could cost ${usd:.4f}, over the ${self.max_usd:.4f} limit")
            self.reserved += usd

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self.reserved -= reserved
            self.spent += actual


@dataclass
class QuestionBudget:
    max_tokens: int | None = None
    used: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self) -> None:
        if self.max_tokens is not None and self.used >= self.max_tokens:
            raise TokenCapReached(f"used {self.used} of {self.max_tokens} tokens")

    def add(self, tokens: int) -> None:
        with self._lock:
            self.used += tokens

    @property
    def warn(self) -> bool:
        return self.max_tokens is not None and self.used >= 0.8 * self.max_tokens


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would resend the API key to another address, so refuse it."""

    def redirect_request(self, *args, **kwargs):
        return None


def _http_post(url: str, body: dict, key: str, timeout: float) -> tuple[int, dict, str]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
        "User-Agent": "python-client"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", "replace")


class Client:
    def __init__(self, budget: RunBudget, log_path: Path, cache_dir: Path = ROOT / "cache",
                 max_concurrent: int = 4, max_retries: int = 5, timeout: float = 120,
                 settings: tuple[str, str] | None = None, transport=_http_post, sleep=time.sleep):
        base, self._key = settings or load_settings()
        if urlparse(base).scheme != "https":
            raise LLMError("the base URL must use https")
        self._url = base.rstrip("/") + "/chat/completions"
        self.budget, self.log_path, self.cache_dir = budget, Path(log_path), Path(cache_dir)
        self.max_retries, self.timeout = max_retries, timeout
        self._transport, self._sleep = transport, sleep
        self._slots = threading.Semaphore(max_concurrent)
        self._log_lock, self._keys_lock = threading.Lock(), threading.Lock()
        self._key_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def complete(self, model: str, messages: list[dict], **kwargs) -> str:
        return self.call(model, messages, **kwargs).text

    def call(self, model: str, messages: list[dict], *, purpose: str = "", question_id: str = "",
             question_budget: QuestionBudget | None = None, attempt: int = 0,
             max_tokens: int, **params) -> Reply:
        """`attempt` is only part of the cache key: a new number asks for a fresh reply."""
        if model not in PRICES:
            raise LLMError(f"no price recorded for {model}")
        if question_budget:
            question_budget.check()
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, **params}
        key = hashlib.sha256(
            json.dumps([self._url, body, attempt], sort_keys=True).encode()).hexdigest()
        with self._keys_lock:
            lock = self._key_locks[key]
        with lock:  # two identical calls at once: the second waits and uses the cache
            reply = self._read_cache(key)
            if reply is None:
                reply = self._send(model, body, key)
                self._write_cache(key, body, attempt, reply)
        if question_budget:
            question_budget.add(reply.tokens)
        self._log(event="call", purpose=purpose, question_id=question_id, cache_key=key,
                  **{k: v for k, v in asdict(reply).items() if k not in ("text", "reasoning")})
        return reply

    # --- sending ------------------------------------------------------------------

    def _send(self, model: str, body: dict, key: str) -> Reply:
        # Worst case: one token per UTF-8 byte of input, and every allowed output token.
        size = len(json.dumps(body["messages"], ensure_ascii=False).encode()) + 200
        worst = cost_usd(model, size, 0, body["max_tokens"])
        error = ""
        for n in range(self.max_retries + 1):
            charged, wait = 0.0, None
            with self._slots:
                self.budget.reserve(worst)
                try:
                    started = time.time()
                    try:
                        status, headers, text = self._transport(
                            self._url, body, self._key, self.timeout)
                    except (OSError, http.client.HTTPException) as e:
                        # it may have been billed, so assume the worst
                        status, headers, text = 0, {}, f"{type(e).__name__}: {e}"
                        charged = worst
                    if status == 200:
                        charged = worst  # until the real usage is read
                        try:
                            reply = self._parse(model, json.loads(text), time.time() - started)
                            charged = reply.list_cost
                            return reply
                        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                            error = f"unreadable response: {type(e).__name__}"
                    else:
                        error = f"HTTP {status}: {self._redact(text)[:300]}"
                        if status and status not in RETRY_STATUS:
                            raise LLMError(error)
                        wait = {k.lower(): v for k, v in headers.items()}.get("retry-after")
                finally:
                    self.budget.settle(worst, charged)
            self._log(event="retry", cache_key=key, try_number=n + 1, error=error)
            if n < self.max_retries:
                try:
                    delay = min(max(float(wait), 0), 120)
                except (TypeError, ValueError):
                    delay = min(2 ** n, 60) * random.uniform(0.75, 1.25)
                self._sleep(delay)
        raise LLMError(f"gave up after {self.max_retries + 1} tries: {error}")

    @staticmethod
    def _parse(model: str, data: dict, seconds: float) -> Reply:
        choice, u = data["choices"][0], data["usage"]
        details = u.get("completion_tokens_details") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        inp, out = u["prompt_tokens"], u["completion_tokens"]
        return Reply(text=choice["message"].get("content") or "", model=model, input_tokens=inp,
                     cached_tokens=cached, output_tokens=out,
                     reasoning_tokens=details.get("reasoning_tokens") or u.get("reasoning_tokens") or 0,
                     finish_reason=choice.get("finish_reason") or "",
                     list_cost=cost_usd(model, inp, cached, out), seconds=round(seconds, 3),
                     reasoning=choice["message"].get("reasoning_content") or "")

    def _redact(self, s: str) -> str:
        return s.replace(self._key, "***")

    # --- cache and log ------------------------------------------------------------

    def _cache_file(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> Reply | None:
        try:
            saved = json.loads(self._cache_file(key).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return Reply(**{**saved["reply"], "from_cache": True})

    def _write_cache(self, key: str, body: dict, attempt: int, reply: Reply) -> None:
        f = self._cache_file(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"request": body, "attempt": attempt, "time": time.time(),
                                   "reply": asdict(reply)}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)

    def _log(self, **row) -> None:
        with self._log_lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": round(time.time(), 3), **row}, ensure_ascii=False) + "\n")

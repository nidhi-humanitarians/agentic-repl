"""Tests for the model client. The network is replaced by a fake."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arepl.llm import (DEEPSEEK, Client, LLMError, QuestionBudget, RunBudget,  # noqa: E402
                       RunBudgetExceeded, TokenCapReached)

KEY = "sk-secret-for-tests"
MSG = [{"role": "user", "content": "hi"}]
OK = (200, {}, json.dumps({
    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 10,
              "prompt_tokens_details": {"cached_tokens": 40},
              "completion_tokens_details": {"reasoning_tokens": 7}}}))


class Net:
    def __init__(self, *results):
        self.results, self.calls = list(results), 0

    def __call__(self, url, body, key, timeout):
        self.calls += 1
        r = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(r, Exception):
            raise r
        return r


def make(tmp_path, net, usd=1.0, sleep=lambda s: None, **kw):
    return Client(RunBudget(usd), tmp_path / "log.jsonl", tmp_path / "cache", transport=net,
                  settings=("https://x.test/v1", KEY), sleep=sleep, **kw)


def run_threads(fn, n):
    ts = [threading.Thread(target=fn, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def test_counts_tokens_and_cost(tmp_path):
    c = make(tmp_path, Net(OK))
    r = c.call(DEEPSEEK, MSG, max_tokens=50)
    assert (r.text, r.tokens, r.cached_tokens, r.reasoning_tokens) == ("OK", 110, 40, 7)
    assert r.list_cost == pytest.approx(60 * .25e-6 + 40 * .03e-6 + 10 * 1e-6)
    assert c.budget.spent == pytest.approx(r.list_cost)
    assert c.budget.reserved == pytest.approx(0)


def test_cache_is_free_but_counts_against_the_cap(tmp_path):
    net = Net(OK)
    c, q = make(tmp_path, net), QuestionBudget(max_tokens=200)
    c.call(DEEPSEEK, MSG, max_tokens=50, question_budget=q)
    spent = c.budget.spent
    r = c.call(DEEPSEEK, MSG, max_tokens=50, question_budget=q)
    assert r.from_cache and net.calls == 1 and c.budget.spent == spent
    assert q.used == 220 and q.warn
    with pytest.raises(TokenCapReached):
        c.call(DEEPSEEK, MSG, max_tokens=50, question_budget=q)


@pytest.mark.parametrize("change", [{"attempt": 1}, {"max_tokens": 51}, {"temperature": 0}])
def test_any_change_misses_the_cache(tmp_path, change):
    net = Net(OK)
    c = make(tmp_path, net)
    c.call(DEEPSEEK, MSG, max_tokens=50)
    c.call(DEEPSEEK, MSG, **{"max_tokens": 50, **change})
    assert net.calls == 2


def test_identical_calls_at_once_are_sent_once(tmp_path):
    sent = []

    def slow(*a):
        sent.append(1)
        time.sleep(.1)
        return OK
    c = make(tmp_path, slow)
    run_threads(lambda i: c.call(DEEPSEEK, MSG, max_tokens=50), 5)
    assert len(sent) == 1


def test_concurrency_limit(tmp_path):
    now, peak, lock = [0], [0], threading.Lock()

    def slow(*a):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        time.sleep(.03)
        with lock:
            now[0] -= 1
        return OK
    c = make(tmp_path, slow, max_concurrent=2)
    run_threads(lambda i: c.call(DEEPSEEK, MSG, max_tokens=50, attempt=i), 8)
    assert peak[0] == 2


def test_retries_and_honors_retry_after(tmp_path):
    slept = []
    net = Net((429, {"Retry-After": "7"}, "slow down"), (503, {}, ""), OK)
    c = make(tmp_path, net, sleep=slept.append)
    assert c.call(DEEPSEEK, MSG, max_tokens=50).text == "OK"
    assert net.calls == 3 and slept[0] == 7


@pytest.mark.parametrize("status", [302, 400, 401, 402])
def test_permanent_errors_do_not_retry(tmp_path, status):
    net = Net((status, {}, "no"))
    c = make(tmp_path, net)
    with pytest.raises(LLMError):
        c.call(DEEPSEEK, MSG, max_tokens=50)
    assert net.calls == 1 and c.budget.spent == 0 and c.budget.reserved == pytest.approx(0)


def test_gives_up_and_assumes_timeouts_were_billed(tmp_path):
    net = Net(TimeoutError("t"))
    c = make(tmp_path, net, max_retries=2)
    with pytest.raises(LLMError):
        c.call(DEEPSEEK, MSG, max_tokens=50)
    assert net.calls == 3 and c.budget.spent > 0 and c.budget.reserved == pytest.approx(0)


def test_unreadable_200_is_retried_and_not_cached(tmp_path):
    net = Net((200, {}, "{}"), OK)
    c = make(tmp_path, net)
    assert c.call(DEEPSEEK, MSG, max_tokens=50).text == "OK" and net.calls == 2


def test_run_budget_stops_before_sending(tmp_path):
    net = Net(OK)
    c = make(tmp_path, net, usd=0.00001)
    with pytest.raises(RunBudgetExceeded):
        c.call(DEEPSEEK, MSG, max_tokens=5000)
    assert net.calls == 0


def test_concurrent_calls_cannot_overshoot_the_run_budget(tmp_path):
    c = make(tmp_path, Net(OK), usd=0.002, max_concurrent=50)
    stopped = []

    def go(i):
        try:
            c.call(DEEPSEEK, MSG, max_tokens=1000, attempt=i)
        except RunBudgetExceeded:
            stopped.append(i)
    run_threads(go, 200)
    assert c.budget.spent <= c.budget.max_usd and stopped


def test_key_never_written_or_shown(tmp_path):
    c = make(tmp_path, Net((400, {}, f"bad key {KEY}")))
    with pytest.raises(LLMError) as e:
        c.call(DEEPSEEK, MSG, max_tokens=50)
    assert KEY not in str(e.value) and KEY not in repr(c)
    c = make(tmp_path, Net((500, {}, f"oops {KEY}"), OK))
    c.call(DEEPSEEK, MSG, max_tokens=50)
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    assert len(files) == 2 and all(KEY not in f.read_text(encoding="utf-8") for f in files)


def test_https_only_and_known_prices_only(tmp_path):
    with pytest.raises(LLMError):
        Client(RunBudget(1), tmp_path / "l", settings=("http://x.test", KEY))
    with pytest.raises(LLMError):
        make(tmp_path, Net(OK)).call("unknown/model", MSG, max_tokens=5)

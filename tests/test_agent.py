"""Tests for the agent loop: scripted model replies, a real session, no network."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arepl.agent import AgentConfig, prompts, run_question  # noqa: E402
from arepl.agent.loop import first_block, parse_final, shorten_history  # noqa: E402
from arepl.agent.native import to_python  # noqa: E402
from arepl.agent.support import is_quote, parse  # noqa: E402
from arepl.data.schema import Passage, Question  # noqa: E402
from arepl.index.bm25 import fingerprint, load_or_build  # noqa: E402
from arepl.llm import LLMError, Reply, RunBudgetExceeded  # noqa: E402

DOCS = [Passage(id="p000000", title="Harbor Light", text="It was directed by Jane Doe.", collection="c", source="s"),
        Passage(id="p000001", title="Jane Doe", text="Jane Doe studied at Lyon.", collection="c", source="s")]
P = {p.id: p for p in DOCS}
Q = Question(id="q1", question="Where did the director of Harbor Light study?", gold_answers=["SECRETGOLD"],
             answer_type="short_phrase", collection="c", gold_passages=["p000001"])
STUDIED = {"fact": "Jane Doe studied at Lyon", "id": "p000001", "quote": "studied at Lyon"}
YES = json.dumps({"facts": [STUDIED]})
NO = json.dumps({"facts": [STUDIED, {"fact": "The director is missing.", "id": None, "quote": None}]})


def code(c):
    return f"Thinking.\n```python\n{c}\n```"


SUBMIT = code("submit('Lyon', ['p000000', 'p000001'])")


class Fake:
    """Scripted replies by purpose; the last one repeats."""

    def __init__(self, agent, support=(YES,), final="ANSWER: Lyon\nCITATIONS: p000001, p999999",
                 tokens=100, finish="stop"):
        self.r = {"agent": list(agent), "support": list(support), "final": [final], "subcall": ["sub answer"]}
        self.tokens, self.finish, self.seen = tokens, finish, []

    def call(self, model, messages, *, purpose, question_id, question_budget=None, **kw):
        if question_budget:
            question_budget.check()
        self.seen.append((purpose, [dict(m) for m in messages]))
        q = self.r[purpose]
        x = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(x, Exception):
            raise x
        if question_budget:
            question_budget.add(self.tokens)
        return Reply(x, model, self.tokens, 0, 0, 0, self.finish, 0.0, 0.0)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("ix")
    load_or_build("c", DOCS, d)
    return d / "c" / fingerprint(DOCS)


def go(fake, folder, **kw):
    return run_question(fake, Q, P, folder, AgentConfig(**kw))


def test_full_run(folder):
    f = Fake([code("search('harbor light')"), code("note('Jane Doe directed it', 'p000000')\nread('p000001')"), SUBMIT])
    r = go(f, folder)
    assert (r["answer"], r["stop"], r["checks_passed"], r["steps_used"]) == ("Lyon", "submitted", True, 3)
    assert r["citations"] == ["p000000", "p000001"] and r["tokens"] == 400   # 3 turns + support check
    assert r["notes"] == [("Jane Doe directed it", "p000000")] and not r["error"]
    last = [m for p, m in f.seen if p == "agent"][-1]
    assert "[Step 1/15]" in last[1]["content"] and "[Step 3/15]" in last[-1]["content"]
    assert "Jane Doe studied at Lyon" in last[-1]["content"]


def test_gold_never_reaches_a_model(folder):
    f = Fake([code("search('harbor light')"), SUBMIT])
    go(f, folder)
    assert "SECRETGOLD" not in str(f.seen)


def test_rejection_is_sent_back(folder):
    f = Fake([code("submit('Paris', ['p000001'])"), SUBMIT], support=[NO, YES])
    r = go(f, folder)
    assert r["checks_passed"] and len(r["rejections"]) == 1 and r["answer"] == "Lyon"
    assert "The director is missing." in [m for p, m in f.seen if p == "agent"][-1][-1]["content"]


def test_third_submission_stands_but_is_not_passed(folder):
    f = Fake([code(f"submit('Paris', ['p000001'])  # {i}") for i in range(3)], support=[NO])
    r = go(f, folder)
    assert (r["answer"], r["checks_passed"], r["stop"], len(r["rejections"])) == ("Paris", False, "submitted", 2)


def test_out_of_steps_gives_final_answer(folder):
    f = Fake([code(f"print({i})") for i in range(9)])
    r = go(f, folder, max_steps=3)
    assert (r["stop"], r["answer"], r["citations"], r["checks_passed"]) == ("steps", "Lyon", ["p000001"], False)
    assert prompts.LAST_STEP in [m for p, m in f.seen if p == "agent"][-1][-1]["content"]
    assert [m["role"] for m in f.seen[-1][1]] == ["system", "user"] + ["assistant", "user"] * 3


def test_stuck(folder):
    r = go(Fake([code("print(1)")]), folder)
    assert r["stop"] == "stuck" and r["answer"] == "Lyon" and r["steps_used"] == 4


def test_token_cap_warns_then_stops(folder):
    f = Fake([code(f"print({i})") for i in range(9)], tokens=100)
    r = go(f, folder, token_cap=500)
    assert r["stop"] == "tokens" and r["token_cap_reached"] and r["answer"] == "Lyon"
    texts = [m[-1]["content"] for p, m in f.seen if p == "agent"]
    assert sum(prompts.BUDGET_WARNING in t for t in texts) == 1 and not any("500" in t for t in texts)


def test_time_limit(folder):
    r = go(Fake([code("print(1)")]), folder, max_seconds=-1)
    assert r["stop"] == "time" and r["answer"] == "Lyon"


def test_no_code_and_cut_off_replies(folder):
    f = Fake(["I think it is Lyon.", SUBMIT])
    assert go(f, folder)["stop"] == "submitted"
    assert prompts.NO_CODE in [m for p, m in f.seen if p == "agent"][-1][-1]["content"]
    f = Fake([SUBMIT], finish="length")
    r = go(f, folder, max_steps=2)
    assert r["stop"] == "steps" and prompts.CUT_OFF in f.seen[1][1][-1]["content"]


def test_subcall_through_the_loop(folder):
    f = Fake([code("llm('where?', read('p000001'))"), SUBMIT])
    r = go(f, folder)
    assert r["subcalls"] == 1 and "sub answer" in [m for p, m in f.seen if p == "agent"][-1][-1]["content"]


def test_model_failure_is_recorded_as_an_empty_answer(folder):
    r = go(Fake([LLMError("down")]), folder)
    assert r["stop"] == "error" and r["answer"] == "" and "down" in r["error"]


def test_run_budget_stops_everything(folder):
    with pytest.raises(RunBudgetExceeded):
        go(Fake([RunBudgetExceeded("x")]), folder)
    with pytest.raises(RunBudgetExceeded):
        go(Fake([SUBMIT], support=[RunBudgetExceeded("x")]), folder)


def test_unreadable_support_check_lets_the_answer_through_and_is_recorded(folder):
    r = go(Fake([SUBMIT], support=["hmm"]), folder)
    assert r["answer"] == "Lyon" and r["support_checks"][0]["supported"] is None


def test_first_block():
    assert first_block("a\n```python\nx\n```\nOutput: 5\n```python\ny\n```") == ("x", "a\n```python\nx\n```", True)
    assert first_block("```python\nx = 1")[0] == "x = 1"
    assert first_block("no code")[0] is None and first_block("```python\n\n```")[0] is None


def test_parse_final():
    assert parse_final("ANSWER: Lyon\nCITATIONS: p000001, p000002.s3") == ("Lyon", ["p000001", "p000002"])
    assert parse_final("**ANSWER:** Lyon")[0] == "Lyon" and parse_final("who knows") == ("", [])


def test_shorten_history():
    ms = [{"role": "system", "content": "s" * 100}, {"role": "user", "content": "q" * 100}]
    for _ in range(5):
        ms += [{"role": "assistant", "content": "a"}, {"role": "user", "content": "x" * 1000}]
    shorten_history(ms, 3500, 50)
    assert len(ms[1]["content"]) == 100 and len(ms[-1]["content"]) == 1000
    assert len(ms[3]["content"]) < 100 and sum(len(m["content"]) for m in ms) <= 3500


def test_support_parse():
    assert parse(YES) == [STUDIED]
    assert parse(NO)[1] == {"fact": "The director is missing.", "id": "", "quote": ""}
    assert parse("```json\n" + YES + "\n```") == [STUDIED]
    for bad in ("yes", '{"supported": true}', '{"facts": []}', '{"facts": [{"id": "p1"}]}',
                '{"facts": [{"fact": "x", "id": 3, "quote": "y"}]}'):
        assert parse(bad) is None


def test_is_quote():
    p = Passage(id="p000009", title="L\u014d\u02bbihi", text="It is 975 m (3,000 ft) below \u201csea level\u201d.",
                collection="c", source="s")
    assert is_quote("975 m (3,000 ft) below 'Sea Level'", p) and is_quote(p.title, p)
    assert not is_quote("", p) and not is_quote("...", p) and not is_quote("75 m", p) and not is_quote("above sea level", p)


@pytest.mark.parametrize("fact", [
    {"fact": "made-up quote", "id": "p000001", "quote": "Jane Doe taught at Lyon"},
    {"fact": "right words, wrong passage", "id": "p000000", "quote": "studied at Lyon"},
    {"fact": "passage not cited", "id": "p000009", "quote": "studied at Lyon"},
    {"fact": "nothing quoted", "id": "p000001", "quote": None}])
def test_support_needs_a_real_quote_for_every_fact(folder, fact):
    f = Fake([SUBMIT, code("submit('Lyon', ['p000000', 'p000001']) # again")], support=[json.dumps({"facts": [STUDIED, fact]}), YES])
    r = go(f, folder)
    assert r["rejections"] == ["No cited passage states: " + fact["fact"]] and r["checks_passed"]
    assert [x["found"] for x in r["support_checks"][0]["facts"]] == [True, False]


def native(*calls):
    """calls: (tool, [(name, is_string, raw)])"""
    o, c = "<​｜DSML｜ ", "<​/｜DSML｜ "
    body = "".join(f'{o}invoke name="{t}">\n' + "".join(
        f'{o}parameter name="{n}" string="{s}">{v}{c}parameter>\n' for n, s, v in ps) + f"{c}invoke>\n"
        for t, ps in calls)
    return f"\n\n{o}calls>\n{body}{c}calls>"


def test_native_calls_become_python():
    assert to_python(native(("read", [("id", "true", "p000530")]))) == "read(id='p000530')"
    assert to_python(native(("grep", [("pattern", "true", "Ohio"), ("ids", "false", '["p000001"]'),
                                      ("limit", "false", "40")]))) == "grep(pattern='Ohio', ids=['p000001'], limit=40)"
    assert to_python(native(("notes", []))) == "notes()"
    two = to_python(native(("read", [("id", "true", "p000001")]), ("read", [("id", "true", "p000002")])))
    assert two == "print(read(id='p000001'))\nprint(read(id='p000002'))"


def test_native_text_cannot_become_code():
    import ast
    bad = "x'); import os; ('\n\"\"\"\\"
    tree = ast.parse(to_python(native(("search", [("query", "true", bad)]))))
    assert len(tree.body) == 1 and tree.body[0].value.keywords[0].value.value == bad
    assert to_python(native(("search", [("query", "true", "a"), ("k", "false", "__import__('os')")]))) is None


@pytest.mark.parametrize("text", [
    native(("open", [("path", "true", "x")])),
    native(("read", [("path", "true", "x")])),
    native(("read", [])),
    native(("read", [("id", "true", "a"), ("id", "true", "b")])),
    native(("search", [("query", "true", "a"), ("k", "false", "NaN")])),
    native(("read", [("id", "true", "p000001")]))[:-12],
    native(("read", [("id", "true", "p000001")])) + " trailing text",
    native(("read", [("id", "true", "p000001")]), ("open", [])),
    "plain text", ""])
def test_native_calls_that_are_not_exactly_ours_are_refused(text):
    assert to_python(text) is None


def test_native_call_runs_in_the_loop(folder):
    f = Fake([native(("read", [("id", "true", "p000001")])), SUBMIT])
    r = go(f, folder)
    assert r["stop"] == "submitted" and r["steps"][0]["native"] and r["steps"][0]["ok"]
    assert not r["steps"][1]["native"]
    last = [m for p, m in f.seen if p == "agent"][-1]
    assert last[2]["content"] == "```python\nread(id='p000001')\n```" and "studied at Lyon" in last[3]["content"]


def test_native_submit_and_broken_call(folder):
    f = Fake([native(("open", [])),
              native(("submit", [("answer", "true", "Lyon"), ("ids", "false", '["p000000", "p000001"]')]))])
    r = go(f, folder)
    assert r["checks_passed"] and r["steps"][0]["code"] is None and r["steps"][0]["native"]
    assert prompts.NATIVE_CALL in [m for p, m in f.seen if p == "agent"][-1][-1]["content"]


def test_final_answer_is_checked_once(folder):
    good = "ANSWER: Lyon\nCITATIONS: p000000, p000001"
    for support, passed, problem in ([YES], True, None), ([NO], False, "No cited passage states: The director is missing."):
        r = go(Fake([code("1")], support=support, final=good), folder, max_steps=2)
        assert (r["answer"], r["stop"], r["checks_passed"], len(r["support_checks"])) == ("Lyon", "steps", passed, 1)
        assert r["steps"][-1]["problem"] == problem and r["rejections"] == []


def test_final_answer_with_a_bad_citation_or_dont_know(folder):
    r = go(Fake([code("1")]), folder, max_steps=2)          # cites p999999
    assert not r["checks_passed"] and r["citations"] == ["p000001"] and not r["support_checks"]
    r = go(Fake([code("1")], final="ANSWER: I don't know\nCITATIONS: none"), folder, max_steps=2)
    assert r["checks_passed"] and r["answer"] == "I don't know" and not r["support_checks"]

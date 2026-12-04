"""Tests for the REPL: a real worker process, fake model calls."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arepl.data.schema import Passage  # noqa: E402
from arepl.index.bm25 import fingerprint, load_or_build  # noqa: E402
from arepl.llm import QuestionBudget, RunBudgetExceeded, TokenCapReached  # noqa: E402
from arepl.repl import Session, SessionError, ToolError  # noqa: E402
from arepl.repl.session import OUTPUT_LIMIT  # noqa: E402
from arepl.repl.tools import Toolbox, check_format  # noqa: E402

DOCS = [Passage(id=f"p{i:06d}", title=t, text=x, collection="c", source="secret-source")
        for i, (t, x) in enumerate([
            ("Harbor Light", "Harbor Light is a film. It was directed by Jane Doe in 1934."),
            ("Jane Doe", "Jane Doe was born in Lyon. She studied at the University of Lyon."),
            ("Pear", "A pear is a fruit.")])]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("ix")
    load_or_build("c", DOCS, d)
    return d / "c" / fingerprint(DOCS)


@pytest.fixture(scope="module")
def s(folder):
    with Session(folder, code_timeout=1.0, grace=2.0) as session:
        yield session


def test_state_persists_and_last_expression_is_shown(s):
    assert s.execute("x = 41").output == "[no output]"
    assert s.execute("x + 1").output == "42"
    s.execute("def f(n):\n    return n * 2")
    assert s.execute("print('hi'); f(x)").output == "hi\n82"


def test_search_grep_read(s):
    assert s.execute("[p.id for p in search('who directed harbor light')]").output.startswith("['p000000'")
    r = s.execute("search('pear')")
    assert "p000002" in r.output and "| Pear |" in r.output
    assert r.calls[0]["tool"] == "search" and r.calls[0]["ids"] == ["p000002"]
    assert "p000001" in s.execute("grep(r'univ\\w+ of lyon')").output
    assert s.execute("grep('zzz')").output == "[no results]"
    assert "[1 of 2 matches" in s.execute("grep('jane doe', limit=1)").output
    assert "born in Lyon" in s.execute("read('p000001')").output
    assert s.execute("read(search('pear')[0])").output == "Pear\nA pear is a fruit."
    assert s.execute("read('p000000.s2')").output == "It was directed by Jane Doe in 1934."
    assert s.execute("set(p.id for p in grep('jane')) & set(p.id for p in grep('1934'))").output == "{'p000000'}"


@pytest.mark.parametrize("code,expect", [
    ("read('p999')", "no passage with ID"), ("grep('(')", "bad pattern"), ("1/0", "ZeroDivisionError"),
    ("a = 1\nb = undefined_name", "line 2: b = undefined_name"), ("def (", "SyntaxError"),
    ("raise SystemExit", "SystemExit"), ("llm('q', 't')", "not available"),
])
def test_errors_are_shown_and_the_session_survives(s, code, expect):
    r = s.execute(code)
    assert not r.ok and expect in r.output and not r.restarted
    assert s.execute("1 + 1").output == "2"


def test_overwritten_tool_comes_back(s):
    s.execute("search = 5")
    assert "p000002" in s.execute("search('pear')").output


def test_long_output_is_cut(s):
    r = s.execute("print('a' * 10000); print('THE END')")
    assert r.truncated and len(r.output) < OUTPUT_LIMIT + 100 and r.output.endswith("THE END")


def test_printing_forever_is_bounded(s):
    r = s.execute("while True: print('x' * 1000)")
    assert r.timed_out and len(r.full_output) < 300_000


def test_timeout_keeps_variables(s):
    s.execute("kept = 7")
    r = s.execute("while True: pass")
    assert r.timed_out and not r.restarted and "ran longer" in r.output
    assert s.execute("kept").output == "7"


def test_uninterruptible_code_restarts_but_keeps_notes(s):
    s.execute("kept = 7; note('Jane Doe directed it', 'p000000')")
    r = s.execute("while True:\n    try:\n        while True: pass\n    except BaseException: pass")
    assert r.restarted and "notes are kept" in r.output
    assert "NameError" in s.execute("kept").output
    assert s.execute("notes()").output == "- Jane Doe directed it [p000000]"


BLOCKED = [
    "open('x.txt', 'w')", "import os", "import subprocess", "import socket", "import ctypes", "import sys",
    "from pathlib import Path", "__import__('os')", "eval('1')", "input()",
    "statistics = __import__('statistics'); statistics.sys.modules['os'].listdir('.')",
    "import random; random._os.system('echo hi')",
    "import random; random._os.listdir('.')",
    "import random; random._os.open('x', 0)",
    "import statistics; statistics.sys.modules['io'].open(r'{env}')",
    "import statistics; statistics.sys.modules['pathlib'].Path(r'{env}').read_text()",
    "import statistics; statistics.sys.modules['subprocess'].run(['cmd', '/c', 'echo hi'])",
    "import statistics; statistics.sys.modules['threading'].Thread(target=print).start()",
    "import statistics; statistics.sys.modules['importlib'].import_module('socket').socket()",
    "import statistics; statistics.sys.modules['ctypes'].string_at(0)",
    "import statistics; statistics.sys.modules['builtins'].open(r'{env}')",
]


@pytest.mark.parametrize("code", BLOCKED)
def test_blocked(s, code):
    r = s.execute(code.replace("{env}", str(ROOT / "README.md")))
    assert not r.ok and "A code-REPL agent" not in r.output, r.output
    assert s.execute("1 + 1").output == "2"


def test_libraries_cannot_read_files(s):
    target = str(ROOT / "README.md")
    for code in (f"import statistics; m = statistics.sys.modules['numpy']; m.fromfile(r'{target}', dtype='u1')",
                 f"import statistics; m = statistics.sys.modules['pyarrow']; m.memory_map(r'{target}').read()",
                 f"import statistics; m = statistics.sys.modules['pyarrow']; m.OSFile(r'{target}').read()"):
        r = s.execute(code)
        assert not r.ok, code
    r = s.execute("import statistics; [m for m in ('pyarrow', 'pandas', 'sqlite3', 'ctypes') if m in statistics.sys.modules]")
    assert r.output in ('[]', "['ctypes']")  # ctypes may be loaded by numpy; its calls are blocked


def test_no_key_or_source_in_worker(s, folder, monkeypatch):
    monkeypatch.setenv("PARTICLE_API_KEY", "sk-should-not-leak")
    with Session(folder) as fresh:
        r = fresh.execute("import random; dict(random._os.environ)")
        assert "PARTICLE" not in r.output and "sk-should" not in r.output
        assert "secret-source" not in fresh.execute("[vars(type(p)) and repr(p) for p in search('pear')]").output


def test_runs_are_repeatable(folder):
    code = "import random\nprint(random.random(), list({'a', 'b', 'c', 'd'}))"
    outs = []
    for _ in range(2):
        with Session(folder) as x:
            outs.append(x.execute(code).output)
    assert outs[0] == outs[1]


def test_model_calls_do_not_use_up_code_time(folder):
    def slow(q, t):
        time.sleep(2.5)
        return "ok"
    with Session(folder, {"llm": slow}, code_timeout=1.0, grace=.5) as x:
        r = x.execute("llm('q', 't')")
        assert r.output == "ok" and not r.timed_out


def test_harness_failure_stops_the_session(folder):
    def boom(q, t):
        raise RunBudgetExceeded("limit")
    x = Session(folder, {"llm": boom})
    with pytest.raises(RunBudgetExceeded):
        x.execute("try:\n    llm('q', 't')\nexcept BaseException: pass")
    with pytest.raises(SessionError):
        x.execute("1")


# --- harness-side tools ---------------------------------------------------------------

class FakeClient:
    def __init__(self, text="Lyon", finish="stop", error=None):
        self.text, self.finish, self.error, self.calls = text, finish, error, 0

    def call(self, *a, **k):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text, finish_reason=self.finish)


def box(client=None, answer_type="short_phrase", **kw):
    return Toolbox(client or FakeClient(), "q1", answer_type, {p.id for p in DOCS}, QuestionBudget(), **kw)


def test_llm_map_through_the_session(folder):
    b = box()
    with Session(folder, b.handlers()) as x:
        assert x.execute("llm_map('where?', search('jane doe'))").output == "['Lyon', 'Lyon']"
    assert b.subcalls == 2


def test_subcall_limits():
    c = FakeClient()
    b = box(c, max_subcalls=3)
    b.llm_map("q", ["a", "b"])
    with pytest.raises(ToolError):
        b.llm_map("q", ["a", "b"])
    assert c.calls == 2 and b.subcalls == 2 and b.subcall_cap_reached
    with pytest.raises(ToolError, match="too long"):
        b.llm("q", "x" * 20000)


def test_token_cap_is_flagged_and_run_budget_propagates():
    b = box(FakeClient(error=TokenCapReached("x")))
    with pytest.raises(ToolError):
        b.llm("q", "t")
    assert b.cap_reached
    with pytest.raises(RunBudgetExceeded):
        box(FakeClient(error=RunBudgetExceeded("x"))).llm("q", "t")


@pytest.mark.parametrize("answer,kind,ok", [
    ("University of Lyon", "short_phrase", True), ("", "short_phrase", False),
    ("word " * 11, "short_phrase", False), ("I don't know", "short_phrase", True),
    ("11.9%", "number", True), ("$ 5.2 million", "number", True), ("yes", "number", True),
    ("about the same as before 5", "number", False), ("Lyon", "number", False),
    ("B", "letter", True), ("E", "letter", False),
])
def test_format_check(answer, kind, ok):
    assert (check_format(answer, kind, ["A", "B"]) is None) is ok


def test_submit_rejects_twice_then_accepts_as_unverified():
    b = box()
    assert "REJECTED" in b.submit("Lyon", ["p999999"])
    assert "REJECTED" in b.submit("Lyon", [])
    assert b.submit("Lyon", ["p999999", "p000001"]) == "accepted"
    assert (b.submission.passed, b.submission.citations) == (False, ["p000001"])
    assert b.submit("Paris", ["p000001"]) == "already accepted" and b.submission.answer == "Lyon"


def test_submit_good_and_support_check():
    b = box(support_check=lambda a, ids: None if a == "Lyon" else "Not supported.")
    assert b.submit("Paris", ["p000001"]) == "REJECTED: Not supported."
    assert b.submit("Lyon", ["p000001.s1", "p000001"]) == "accepted"
    assert b.submission.passed and b.submission.citations == ["p000001"]


def test_submit_through_the_session(folder):
    b = box()
    with Session(folder, b.handlers()) as x:
        assert x.execute("submit('Lyon', search('jane doe lyon')[0])").output == "accepted"
    assert b.submission.citations == ["p000001"]


# --- show() and read() ------------------------------------------------------------------

FILLER = "Nothing of interest is in this sentence at all. " * 12
LONG = [Passage(id=f"p{i:06d}", title=f"Village {i}", text=f"{FILLER}The lighthouse {i} was built by Ada Marsh. {FILLER}",
                collection="c2", source="s") for i in range(12)]


@pytest.fixture
def fresh(folder):
    with Session(folder) as x:
        yield x


@pytest.fixture
def long(tmp_path):
    load_or_build("c2", LONG, tmp_path)
    with Session(tmp_path / "c2" / fingerprint(LONG)) as x:
        yield x


def test_read_works_like_text_and_like_a_passage(fresh):
    r = fresh.execute("p = read('p000002'); print(p.id, '|', p.title, '|', p.text, '|', p[:4], '|', len(p.sentences), '|', p.upper()[:4])")
    assert r.output == "p000002 | Pear | A pear is a fruit. | Pear | 1 | PEAR"


def test_re_is_ready(fresh):
    assert fresh.execute("re.findall('a+', 'baab'), json.dumps([1]), math.sqrt(4)").output == "(['aa'], '[1]', 2.0)"


def test_show_does_not_repeat(fresh):
    first = fresh.execute("show(search('pear')); show(search('fruit'))").output
    assert first == "p000002 | Pear | A pear is a fruit."
    assert fresh.execute("show('p000002')").output == "[shown earlier: p000002 Pear]"
    assert fresh.execute("show('p000002'); show('p000002')").output.count("Pear") == 1
    assert fresh.execute("show(read('p000002'))").output == "Pear\nA pear is a fruit."
    assert "A pear is a fruit" in fresh.execute("read('p000002')").output


def test_show_takes_passages_ids_and_lists(fresh):
    assert fresh.execute("show(search('pear')[0])").output.startswith("p000002")
    assert fresh.execute("show(['p000000', 'p000001'])").output.count("\n") == 1
    assert fresh.execute("show([])").output == "[no output]"
    assert "no passage with ID" in fresh.execute("show('p999999')").output


def test_show_picks_the_part_that_matches(long):
    out = long.execute("show(search('who built the lighthouse 3', k=1))").output
    assert "The lighthouse 3 was built by Ada Marsh" in out and len(out) < 450 and "..." in out
    assert "Ada Marsh" in long.execute("show(grep('lighthouse 5 was'))").output


def test_show_gives_another_part_of_a_long_passage(long):
    assert "Ada Marsh" not in long.execute("show('p000004')").output            # the beginning
    assert "Ada Marsh" in long.execute("show(search('lighthouse 4', k=1))").output    # another part
    assert "shown earlier" in long.execute("show(search('lighthouse 4', k=1))").output


def test_show_stops_when_the_output_is_full_and_shows_the_rest_later(long):
    r = long.execute("show(search('lighthouse', k=12))")
    assert len(r.output) <= OUTPUT_LIMIT and not r.truncated and "no room left" in r.output
    ids = [f"p{i:06d}" for i in range(12)]
    left = [i for i in ids if f"{i} | " not in r.output]
    assert left and "shown earlier" not in long.execute(f"show([p for p in search('lighthouse', k=12) if p.id in {left[:3]}])").output


def test_parts_lost_in_the_cut_are_not_counted_as_shown(long):
    r = long.execute("print('x' * 2200); show(search('lighthouse 2', k=1)); print('y' * 3000)")
    assert r.truncated and "Ada Marsh" not in r.output
    assert "Ada Marsh" in long.execute("show(search('lighthouse 2', k=1))").output
    assert "Ada Marsh" in long.execute("show(search('lighthouse 6', k=1)); 1/0").output    # seen despite the error
    assert "shown earlier" in long.execute("show(search('lighthouse 6', k=1))").output


def test_ids_work_without_quotes(fresh):
    assert fresh.execute("show([p000002]); print(p000001)").output == "p000002 | Pear | A pear is a fruit.\np000001"
    assert "NameError" in fresh.execute("p999999").output

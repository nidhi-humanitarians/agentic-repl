"""The one-time rule for the held-out and sealed sets in the run scripts. No data, no network."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_agent  # noqa: E402

QS = [SimpleNamespace(id=f"q{i:03d}") for i in range(30)]


def args(**kw):
    base = dict(dataset="musique_test", n=None, fresh=False, skip=0, once=False, trial=0, systems=["agent"])
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture(autouse=True)
def log(tmp_path, monkeypatch):
    path = tmp_path / "once_runs.json"
    monkeypatch.setattr(run_agent, "ONCE_LOG", path)
    return path


def test_sealed_sets_need_once():
    with pytest.raises(SystemExit, match="only with --once"):
        run_agent.select(args(), QS)
    with pytest.raises(SystemExit, match="do not apply"):
        run_agent.select(args(once=True, n=5), QS)
    with pytest.raises(SystemExit, match="do not apply"):
        run_agent.select(args(once=True, fresh=True), QS)


def test_once_runs_every_question_in_a_fixed_order():
    got = run_agent.select(args(once=True), QS[::-1])
    assert [q.id for q in got] == [q.id for q in QS]


def test_trial_takes_the_first_few_and_is_allowed_after_a_run(log):
    assert len(run_agent.select(args(once=True, trial=3), QS)) == 3
    run_agent.record_once("musique_test", "agent", Path("x"), {"questions": 30})
    assert len(run_agent.select(args(once=True, trial=3), QS)) == 3


def test_a_second_run_is_refused(log):
    run_agent.record_once("musique_test", "agent", Path("logs/run1"), {"questions": 30})
    with pytest.raises(SystemExit, match="already run once"):
        run_agent.select(args(once=True), QS)
    assert run_agent.select(args(once=True, dataset="hotpotqa_test"), QS)          # other sets are free
    assert run_agent.select(args(once=True, systems=["memory", "retrieval"]), QS)  # other systems too
    assert json.loads(log.read_text())["musique_test/agent"]["log"] == "run1"


def test_tuning_sets_keep_their_rules():
    with pytest.raises(SystemExit, match="only for"):
        run_agent.select(args(dataset="musique_val_tune", n=5, once=True), QS)
    with pytest.raises(SystemExit, match="required"):
        run_agent.select(args(dataset="musique_val_tune"), QS)

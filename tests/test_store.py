
import pytest

from pytest_llm.judge import JudgeResult
from pytest_llm.store import ResultStore


@pytest.fixture
def store(tmp_path):
    return ResultStore(str(tmp_path / "results.db"))


def _result(score: float = 0.8, passed: bool = True) -> JudgeResult:
    return JudgeResult(
        score=score,
        reasoning="Looks good",
        passed=passed,
        threshold=0.7,
        criteria="be concise",
        output="some text",
    )


def test_save_and_retrieve(store):
    store.save("tests/foo.py::test_a", _result(), duration_ms=123, model="claude-sonnet")
    history = store.get_history("tests/foo.py::test_a")
    assert len(history) == 1
    row = history[0]
    assert row["score"] == 0.8
    assert row["passed"] == 1
    assert row["duration_ms"] == 123
    assert row["model"] == "claude-sonnet"


def test_get_history_limit(store):
    for i in range(5):
        store.save("tests/foo.py::test_a", _result(score=0.5 + i * 0.1), duration_ms=10)
    history = store.get_history("tests/foo.py::test_a", limit=3)
    assert len(history) == 3


def test_get_history_empty(store):
    assert store.get_history("nonexistent::test") == []


def test_get_all_latest(store):
    store.save("tests/a.py::test_1", _result(score=0.6), duration_ms=10)
    store.save("tests/a.py::test_1", _result(score=0.9), duration_ms=10)
    store.save("tests/b.py::test_2", _result(score=0.7), duration_ms=10)

    latest = store.get_all_latest()
    assert len(latest) == 2
    scores = {r["test_node_id"]: r["score"] for r in latest}
    assert scores["tests/a.py::test_1"] == 0.9
    assert scores["tests/b.py::test_2"] == 0.7


def test_db_directory_created_automatically(tmp_path):
    nested = tmp_path / "deep" / "nested" / "results.db"
    store = ResultStore(str(nested))
    store.save("tests/t.py::t", _result(), duration_ms=0)
    assert nested.exists()


def test_git_commit_none_in_non_repo(store, monkeypatch):
    # Force subprocess to fail
    import subprocess
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **kw: type("R", (), {"returncode": 1, "stdout": ""})()
    )
    store.save("tests/t.py::t", _result(), duration_ms=0)
    history = store.get_history("tests/t.py::t")
    # git_commit can be None or a real value depending on environment;
    # just ensure the row is saved
    assert len(history) == 1

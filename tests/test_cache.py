import pytest

from pytest_llm.cache import JudgeCache
from pytest_llm.judge import JudgeResult


@pytest.fixture
def cache(tmp_path):
    return JudgeCache(str(tmp_path / "cache.db"))


def _result(score: float = 0.8) -> JudgeResult:
    return JudgeResult(
        score=score,
        reasoning="Solid response.",
        passed=score >= 0.7,
        threshold=0.7,
        criteria="be helpful",
        output="some output",
    )


def test_miss_returns_none(cache):
    assert cache.get("nonexistent-key") is None


def test_set_and_get(cache):
    result = _result(0.75)
    key = cache.make_key("output", "criteria", None, "claude-sonnet")
    cache.set(key, result)
    retrieved = cache.get(key)
    assert retrieved is not None
    assert retrieved.score == 0.75
    assert retrieved.reasoning == "Solid response."


def test_make_key_deterministic(cache):
    k1 = cache.make_key("out", "crit", "ctx", "model")
    k2 = cache.make_key("out", "crit", "ctx", "model")
    assert k1 == k2


def test_make_key_differs_on_context(cache):
    k1 = cache.make_key("out", "crit", "ctx1", "model")
    k2 = cache.make_key("out", "crit", "ctx2", "model")
    assert k1 != k2


def test_make_key_differs_on_model(cache):
    k1 = cache.make_key("out", "crit", None, "model-a")
    k2 = cache.make_key("out", "crit", None, "model-b")
    assert k1 != k2


def test_set_overwrites(cache):
    key = cache.make_key("out", "crit", None, "model")
    cache.set(key, _result(0.5))
    cache.set(key, _result(0.9))
    retrieved = cache.get(key)
    assert retrieved is not None
    assert retrieved.score == 0.9


def test_passed_computed_from_score(cache):
    result = _result(0.5)  # below default threshold of 0.7
    result.threshold = 0.7
    key = cache.make_key("out", "crit", None, "m")
    cache.set(key, result)
    retrieved = cache.get(key)
    assert retrieved is not None
    assert retrieved.passed is False


def test_cache_db_dir_created(tmp_path):
    nested = tmp_path / "a" / "b" / "cache.db"
    c = JudgeCache(str(nested))
    key = c.make_key("x", "y", None, "m")
    c.set(key, _result())
    assert nested.exists()

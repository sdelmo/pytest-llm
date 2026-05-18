"""
Integration tests for the pytest plugin using pytester.
"""
import pytest


@pytest.fixture
def llm_testdir(pytester):
    """Set up a pytester instance with a dummy API key and installed plugin."""
    pytester.makeini("[pytest]\n")
    return pytester


def _write_conftest(pytester, extra: str = "") -> None:
    pytester.makeconftest(
        f"""\
import os
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")
{extra}
"""
    )


def _mock_judge_patch() -> str:
    """Return a conftest snippet that patches Judge._call_anthropic."""
    return """\
import json
from unittest.mock import patch
import pytest

@pytest.fixture(autouse=True)
def _patch_judge(monkeypatch):
    import pytest_llm.judge as _j
    def fake_call(self, user_msg):
        return json.dumps({"score": 0.85, "reasoning": "Mocked.", "passed": True})
    monkeypatch.setattr(_j.Judge, "_call_anthropic", fake_call)
"""


class TestPluginOptions:
    def test_llm_no_cache_flag_exists(self, pytester):
        """--llm-no-cache is registered."""
        _write_conftest(pytester)
        result = pytester.runpytest("--help")
        result.stdout.fnmatch_lines(["*--llm-no-cache*"])

    def test_llm_show_reasoning_flag_exists(self, pytester):
        _write_conftest(pytester)
        result = pytester.runpytest("--help")
        result.stdout.fnmatch_lines(["*--llm-show-reasoning*"])


class TestLlmJudgeFixture:
    def test_simple_form_passes(self, pytester):
        _write_conftest(pytester, _mock_judge_patch())
        pytester.makepyfile(
            """\
def test_simple(llm_judge):
    result = llm_judge(
        output="The sky is blue.",
        criteria="should describe color of sky",
        threshold=0.7,
    )
    assert result.passed
"""
        )
        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1)

    def test_marker_form_passes(self, pytester):
        _write_conftest(pytester, _mock_judge_patch())
        pytester.makepyfile(
            """\
import pytest

@pytest.mark.llm(criteria="describe sky color", threshold=0.7)
def test_marker(llm_judge):
    result = llm_judge("The sky is blue.")
    assert result.passed
"""
        )
        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1)

    def test_missing_criteria_raises(self, pytester):
        _write_conftest(pytester, _mock_judge_patch())
        pytester.makepyfile(
            """\
def test_no_criteria(llm_judge):
    result = llm_judge(output="hello")
    assert result.passed
"""
        )
        result = pytester.runpytest("-v")
        result.assert_outcomes(failed=1)

    def test_score_below_threshold_fails_assertion(self, pytester):
        _write_conftest(
            pytester,
            """\
import json
from unittest.mock import patch
import pytest

@pytest.fixture(autouse=True)
def _patch_judge(monkeypatch):
    import pytest_llm.judge as _j
    def fake_call(self, user_msg):
        return json.dumps({"score": 0.4, "reasoning": "Poor.", "passed": False})
    monkeypatch.setattr(_j.Judge, "_call_anthropic", fake_call)
""",
        )
        pytester.makepyfile(
            """\
def test_low_score(llm_judge):
    result = llm_judge(output="bad output", criteria="be great", threshold=0.8)
    assert result.passed, f"score={result.score:.2f}: {result.reasoning}"
"""
        )
        result = pytester.runpytest("-v")
        result.assert_outcomes(failed=1)

    def test_missing_api_key_raises_usage_error(self, pytester):
        pytester.makeconftest(
            """\
import os
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
"""
        )
        pytester.makepyfile("def test_dummy(): pass")
        result = pytester.runpytest("-v")
        assert result.ret != 0

    def test_result_has_expected_fields(self, pytester):
        _write_conftest(pytester, _mock_judge_patch())
        pytester.makepyfile(
            """\
def test_fields(llm_judge):
    result = llm_judge(
        output="some text",
        criteria="be clear",
        threshold=0.6,
    )
    assert 0.0 <= result.score <= 1.0
    assert isinstance(result.reasoning, str)
    assert isinstance(result.passed, bool)
    assert result.threshold == 0.6
    assert result.criteria == "be clear"
    assert result.output == "some text"
"""
        )
        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1)

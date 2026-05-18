import json
from unittest.mock import patch

import pytest

from pytest_llm.config import LLMTestConfig
from pytest_llm.judge import Judge, JudgeError, JudgeResult, _parse_json


def _make_config(**kwargs) -> LLMTestConfig:
    cfg = LLMTestConfig()
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def _mock_response(score: float, reasoning: str = "Looks good.", passed: bool = True) -> str:
    return json.dumps({"score": score, "reasoning": reasoning, "passed": passed})


class TestParseJson:
    def test_valid_json(self):
        raw = '{"score": 0.8, "reasoning": "ok", "passed": true}'
        result = _parse_json(raw)
        assert result is not None
        assert result["score"] == 0.8

    def test_strips_markdown_fences(self):
        raw = '```json\n{"score": 0.7, "reasoning": "ok", "passed": true}\n```'
        result = _parse_json(raw)
        assert result is not None
        assert result["score"] == 0.7

    def test_invalid_json_returns_none(self):
        assert _parse_json("not json at all") is None

    def test_empty_returns_none(self):
        assert _parse_json("") is None


class TestJudgeScore:
    def _make_judge(self, **kwargs) -> Judge:
        return Judge(_make_config(**kwargs))

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_basic_score(self, mock_call):
        mock_call.return_value = _mock_response(0.85)
        judge = self._make_judge()
        result = judge.score("some output", "be helpful")
        assert isinstance(result, JudgeResult)
        assert result.score == 0.85
        assert result.passed is True
        assert result.threshold == 0.7  # default

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_custom_threshold(self, mock_call):
        mock_call.return_value = _mock_response(0.65, passed=False)
        judge = self._make_judge()
        result = judge.score("output", "criteria", threshold=0.8)
        assert result.threshold == 0.8
        assert result.passed is False

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_retry_on_bad_json(self, mock_call):
        # First call returns garbage, second returns valid JSON
        mock_call.side_effect = ["not json", _mock_response(0.7)]
        judge = self._make_judge()
        result = judge.score("output", "criteria")
        assert result.score == 0.7
        assert mock_call.call_count == 2

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_raises_judge_error_after_two_failures(self, mock_call):
        mock_call.return_value = "still not json"
        judge = self._make_judge()
        with pytest.raises(JudgeError, match="unparseable JSON"):
            judge.score("output", "criteria")

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_n_samples_averages(self, mock_call):
        mock_call.side_effect = [
            _mock_response(0.6),
            _mock_response(0.8),
        ]
        judge = self._make_judge(n_samples=2)
        result = judge.score("output", "criteria")
        assert abs(result.score - 0.7) < 1e-9
        assert "---" in result.reasoning  # joined with separator

    @patch("pytest_llm.judge.Judge._call_openai")
    def test_openai_provider(self, mock_call):
        mock_call.return_value = _mock_response(0.75)
        judge = self._make_judge(provider="openai")
        result = judge.score("output", "criteria")
        assert result.score == 0.75
        mock_call.assert_called_once()

    def test_unknown_provider_raises(self):
        judge = self._make_judge(provider="unknown")
        with pytest.raises(ValueError, match="Unknown provider"):
            judge.score("output", "criteria")

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_context_included_in_prompt(self, mock_call):
        mock_call.return_value = _mock_response(0.9)
        judge = self._make_judge()
        judge.score("output", "criteria", context="my context doc")
        call_args = mock_call.call_args[0][0]
        assert "my context doc" in call_args

    @patch("pytest_llm.judge.Judge._call_anthropic")
    def test_result_fields_populated(self, mock_call):
        mock_call.return_value = _mock_response(0.8, reasoning="Great response!")
        judge = self._make_judge()
        result = judge.score("the output", "the criteria")
        assert result.criteria == "the criteria"
        assert result.output == "the output"
        assert result.reasoning == "Great response!"

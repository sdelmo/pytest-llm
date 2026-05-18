from __future__ import annotations

import json
from dataclasses import dataclass

from pytest_llm.config import LLMTestConfig


class JudgeError(Exception):
    """Raised when the judge returns unparseable JSON after retries."""


@dataclass
class JudgeResult:
    score: float
    reasoning: str
    passed: bool
    threshold: float
    criteria: str
    output: str


_SYSTEM_PROMPT = (
    "You are an expert evaluator assessing the quality of AI-generated text.\n"
    "You must respond with valid JSON only. No other text."
)

_USER_TEMPLATE = """\
Evaluate the following output against the given criteria.

CRITERIA: {criteria}

OUTPUT TO EVALUATE:
{output}

{context_block}
Respond with this exact JSON:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<one paragraph explaining the score>",
  "passed": <true if score meets threshold of {threshold}, else false>
}}

Score 1.0 = perfectly meets criteria. Score 0.0 = completely fails criteria.
Be calibrated. Most outputs should score between 0.3 and 0.9.\
"""


class Judge:
    def __init__(self, config: LLMTestConfig) -> None:
        self._config = config

    def score(
        self,
        output: str,
        criteria: str,
        context: str | None = None,
        threshold: float | None = None,
    ) -> JudgeResult:
        effective_threshold = threshold if threshold is not None else self._config.default_threshold

        if self._config.n_samples > 1:
            return self._score_multi(output, criteria, context, effective_threshold)
        return self._score_once(output, criteria, context, effective_threshold)

    def _score_multi(
        self,
        output: str,
        criteria: str,
        context: str | None,
        threshold: float,
    ) -> JudgeResult:
        results = [
            self._score_once(output, criteria, context, threshold)
            for _ in range(self._config.n_samples)
        ]
        avg_score = sum(r.score for r in results) / len(results)
        combined_reasoning = "\n---\n".join(r.reasoning for r in results)
        return JudgeResult(
            score=avg_score,
            reasoning=combined_reasoning,
            passed=avg_score >= threshold,
            threshold=threshold,
            criteria=criteria,
            output=output,
        )

    def _score_once(
        self,
        output: str,
        criteria: str,
        context: str | None,
        threshold: float,
    ) -> JudgeResult:
        context_block = ""
        if context:
            context_block = f"CONTEXT (source document / input):\n{context}\n"

        user_msg = _USER_TEMPLATE.format(
            criteria=criteria,
            output=output,
            context_block=context_block,
            threshold=threshold,
        )

        raw = self._call_api(user_msg)
        parsed = _parse_json(raw)
        if parsed is None:
            # Retry once
            raw = self._call_api(user_msg)
            parsed = _parse_json(raw)
            if parsed is None:
                raise JudgeError(
                    f"Judge returned unparseable JSON after 2 attempts. Raw response:\n{raw}"
                )

        score = float(parsed["score"])
        return JudgeResult(
            score=score,
            reasoning=str(parsed.get("reasoning", "")),
            passed=score >= threshold,
            threshold=threshold,
            criteria=criteria,
            output=output,
        )

    def _call_api(self, user_msg: str) -> str:
        if self._config.provider == "anthropic":
            return self._call_anthropic(user_msg)
        elif self._config.provider == "openai":
            return self._call_openai(user_msg)
        else:
            raise ValueError(f"Unknown provider: {self._config.provider!r}")

    def _call_anthropic(self, user_msg: str) -> str:
        # Lazy import so openai-only users don't need anthropic installed
        import anthropic

        client = anthropic.Anthropic()
        response = client.messages.create(
            model=self._config.model,
            max_tokens=1024,
            temperature=self._config.temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        return response.content[0].text

    def _call_openai(self, user_msg: str) -> str:
        # Lazy import so anthropic-only users don't need openai installed
        import openai

        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=self._config.model,
            temperature=self._config.temperature,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        return response.choices[0].message.content or ""


def _parse_json(raw: str) -> dict | None:
    raw = raw.strip()
    # Some models wrap JSON in ```json ... ``` even when instructed not to
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(
            line for line in lines if not line.startswith("```")
        )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None

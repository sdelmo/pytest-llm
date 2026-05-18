from __future__ import annotations

import os
import time

import pytest

from pytest_llm.cache import JudgeCache
from pytest_llm.config import LLMTestConfig, load_config
from pytest_llm.judge import Judge
from pytest_llm.store import ResultStore


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm", "pytest-llm options")
    group.addoption(
        "--llm-no-cache",
        action="store_true",
        default=False,
        help="Bypass the judge cache for this run.",
    )
    group.addoption(
        "--llm-show-reasoning",
        action="store_true",
        default=False,
        help="Print judge reasoning in test output.",
    )
    group.addoption(
        "--llm-update-baseline",
        action="store_true",
        default=False,
        help="(v0.2 stub) Update baseline thresholds.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "llm: mark a test as an LLM regression test")

    llm_config = load_config(config)

    # CLI flags override config
    if config.getoption("--llm-no-cache", default=False):
        llm_config.cache_enabled = False
    if config.getoption("--llm-show-reasoning", default=False):
        llm_config.show_reasoning = True

    # Validate API key at configure time so we fail fast
    _check_api_key(llm_config)

    # Attach to config so the llm_judge fixture can reach shared instances without
    # re-initializing the DB connections or re-reading config on every test.
    config._llm_config = llm_config  # type: ignore[attr-defined]
    config._llm_judge = Judge(llm_config)  # type: ignore[attr-defined]
    config._llm_cache = JudgeCache(llm_config.cache_path)  # type: ignore[attr-defined]
    config._llm_store = ResultStore(llm_config.db_path)  # type: ignore[attr-defined]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # No-op for MVP; reserved for future filtering by @pytest.mark.llm
    pass


@pytest.fixture
def llm_judge(request: pytest.FixtureRequest):
    """
    Fixture providing a callable judge.

    Simple form:
        result = llm_judge(output=text, criteria="...", context="...", threshold=0.8)

    Marker form (criteria/threshold from @pytest.mark.llm):
        result = llm_judge(output)   # or llm_judge(output, context=...)
    """
    pytest_config = request.config
    llm_config: LLMTestConfig = pytest_config._llm_config  # type: ignore[attr-defined]
    judge: Judge = pytest_config._llm_judge  # type: ignore[attr-defined]
    cache: JudgeCache = pytest_config._llm_cache  # type: ignore[attr-defined]
    store: ResultStore = pytest_config._llm_store  # type: ignore[attr-defined]

    # Pull marker kwargs if present
    marker = request.node.get_closest_marker("llm")
    marker_criteria: str | None = None
    marker_threshold: float | None = None
    marker_context_fixture: str | None = None
    if marker:
        marker_criteria = marker.kwargs.get("criteria")
        marker_threshold = marker.kwargs.get("threshold")
        marker_context_fixture = marker.kwargs.get("context_fixture")

    def _judge(
        output: str | None = None,
        criteria: str | None = None,
        context: str | None = None,
        threshold: float | None = None,
        **kwargs,
    ):
        # Support positional-only output as first arg
        if output is None and "output" in kwargs:
            output = kwargs.pop("output")

        effective_output = output or ""
        effective_criteria = criteria or marker_criteria
        effective_threshold = threshold if threshold is not None else marker_threshold

        if effective_criteria is None:
            raise ValueError(
                "criteria must be provided either in llm_judge() or via @pytest.mark.llm(criteria=...)"
            )

        # Resolve context_fixture
        effective_context = context
        if effective_context is None and marker_context_fixture:
            effective_context = request.getfixturevalue(marker_context_fixture)

        cache_key = cache.make_key(
            effective_output, effective_criteria, effective_context, llm_config.model
        )

        cached = None
        if llm_config.cache_enabled:
            cached = cache.get(cache_key)

        if cached is not None:
            result = cached
            duration_ms = 0  # No API call was made; store 0 so reports don't skew latency stats
        else:
            t0 = time.monotonic()
            result = judge.score(
                output=effective_output,
                criteria=effective_criteria,
                context=effective_context,
                threshold=effective_threshold,
            )
            duration_ms = int((time.monotonic() - t0) * 1000)
            if llm_config.cache_enabled:
                cache.set(cache_key, result)

        store.save(
            test_node_id=request.node.nodeid,
            result=result,
            duration_ms=duration_ms,
            model=llm_config.model,
        )

        if llm_config.show_reasoning:
            # add_report_section surfaces in pytest's -v output and in the failure body
            request.node.add_report_section(
                "call", "llm judge reasoning", result.reasoning
            )

        return result

    return _judge


def _check_api_key(config: LLMTestConfig) -> None:
    if config.provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise pytest.UsageError(
                "pytest-llm: ANTHROPIC_API_KEY not set. "
                "Export it or add it to your environment."
            )
    elif config.provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise pytest.UsageError(
                "pytest-llm: OPENAI_API_KEY not set. "
                "Export it or add it to your environment."
            )

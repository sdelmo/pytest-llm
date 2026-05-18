# pytest-llm

## What it is

`pytest-llm` is a pytest plugin for writing regression tests against LLM-powered functions. Instead of asserting exact string matches (which are brittle for generative output), you describe what good output looks like in plain English, and an LLM judge scores the result on a 0–1 scale. Results are persisted in SQLite so you can track quality over time, fail CI when scores drop, and see trends with a built-in report command.

---

## Install

```bash
pip install pytest-llm
```

---

## Quick start

```python
# test_my_feature.py
import pytest
from my_app import generate_answer

@pytest.mark.llm(criteria="accurate, concise, cites no false facts", threshold=0.8)
def test_answer_quality(llm_judge):
    output = generate_answer("What is the capital of France?")
    result = llm_judge(output)
    assert result.passed, f"score={result.score:.2f}: {result.reasoning}"
```

```bash
export ANTHROPIC_API_KEY=sk-ant-...
pytest tests/ -m llm
```

---

## Configuration

Add a `[tool.pytest-llm]` section to `pyproject.toml`:

```toml
[tool.pytest-llm]
model = "claude-sonnet-4-20250514"   # judge model
provider = "anthropic"               # "anthropic" or "openai"
default_threshold = 0.7              # minimum passing score
n_samples = 1                        # run judge N times and average
temperature = 0.0                    # judge temperature (not your LLM's)
db_path = ".pytest-llm/results.db"  # results database
cache_enabled = true                 # cache judge calls
cache_path = ".pytest-llm/cache.db" # cache database
show_reasoning = false               # print judge reasoning in output
```

All fields are optional — the defaults above apply when omitted.

---

## Fixtures & markers

### `llm_judge` fixture

The fixture is a callable. Two usage forms:

**Explicit form** — everything passed inline:

```python
def test_my_feature(llm_judge):
    output = my_llm_fn("some input")
    result = llm_judge(
        output=output,
        criteria="The response should answer the question directly and cite no false facts.",
        context="some input",   # optional: source doc / prompt fed to your LLM
        threshold=0.75,         # optional: overrides config default
    )
    assert result.passed, f"LLM quality regression: score={result.score:.2f}\n{result.reasoning}"
```

**Marker form** — criteria declared at the test level:

```python
@pytest.mark.llm(criteria="concise summary, no hallucinations", threshold=0.8)
def test_summarizer(llm_judge, my_doc_fixture):
    output = summarize(my_doc_fixture)
    result = llm_judge(output, context=my_doc_fixture)
    assert result.passed, f"score={result.score:.2f}: {result.reasoning}"
```

### `@pytest.mark.llm` kwargs

| Kwarg | Type | Description |
|---|---|---|
| `criteria` | `str` | Human-readable description of what good output looks like |
| `threshold` | `float` | Minimum score to pass (0.0–1.0) |
| `context_fixture` | `str` | Name of a fixture whose value is passed as `context` |

### `JudgeResult` fields

| Field | Type | Description |
|---|---|---|
| `score` | `float` | 0.0–1.0 quality score |
| `reasoning` | `str` | Judge's one-paragraph explanation |
| `passed` | `bool` | `True` if `score >= threshold` |
| `threshold` | `float` | Threshold used for this evaluation |
| `criteria` | `str` | Criteria used |
| `output` | `str` | The text that was evaluated |

### CLI flags

| Flag | Description |
|---|---|
| `--llm-no-cache` | Bypass the cache for this run |
| `--llm-show-reasoning` | Print judge reasoning in test output |

---

## The `report` command

```
$ pytest-llm report

pytest-llm Quality Report
==========================

TEST                                         LATEST SCORE   TREND      RUNS   STATUS
tests/test_summarizer.py::test_summary       0.84           ↑ +0.06    12     ✓ PASS
tests/test_classifier.py::test_label         0.61           ↓ -0.11    8      ✗ FAIL
tests/test_extractor.py::test_dates          0.79           →  0.00    5      ✓ PASS

Overall: 2/3 tests passing
```

Show history for a specific test:

```bash
pytest-llm report --test "tests/test_summarizer.py::test_summary" --history 10
```

Filter to one test:

```bash
pytest-llm report --test "tests/test_summarizer.py::test_summary"
```

Use a custom database:

```bash
pytest-llm report --db path/to/results.db
```

---

## How the judge works

Each call to `llm_judge()` sends a structured prompt to the configured LLM (Anthropic or OpenAI). The judge is asked to evaluate the output against your criteria and return a JSON object with a `score` (0.0–1.0) and a `reasoning` paragraph.

**Caching:** The cache key is a SHA-256 hash of `output + criteria + context + model`. If you run the same test twice with the same inputs, the second run is instant and free — the cached result is returned directly. Use `--llm-no-cache` to force a fresh evaluation.

**Persistence:** Every result (cached or not) is written to the SQLite results database. This is what powers the `report` command's trend calculations.

---

## CI/CD integration

```yaml
name: LLM Regression Tests
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install pytest-llm
      - run: pytest tests/ -m llm --llm-no-cache
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

Use `--llm-no-cache` in CI so every run gets a fresh evaluation. To persist results across runs, cache the `.pytest-llm/` directory.

---

## Limitations

**Non-determinism.** LLM judges are probabilistic. The same output may score 0.78 one run and 0.81 the next. Set thresholds with enough margin (e.g. 0.7 not 0.79) and use `n_samples > 1` to average out noise for critical tests.

**Judge reliability.** The judge is an LLM, so it inherits all the usual caveats: it can be inconsistent, sycophantic, or miscalibrated for certain domains. Treat scores as directional signals, not ground truth.

**Cost.** Each un-cached `llm_judge()` call makes a real API request. For large test suites, costs can add up. Use caching in development and reserve `--llm-no-cache` for CI.

**Latency.** Judge calls add latency to your test suite. Each call typically takes 1–5 seconds. Use `n_samples=1` (the default) unless you specifically need averaged scores.

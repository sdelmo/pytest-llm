from pytest_llm.config import LLMTestConfig, _build_config, _parse_bool


def test_defaults():
    cfg = LLMTestConfig()
    assert cfg.model == "claude-sonnet-4-20250514"
    assert cfg.provider == "anthropic"
    assert cfg.default_threshold == 0.7
    assert cfg.n_samples == 1
    assert cfg.temperature == 0.0
    assert cfg.db_path == ".pytest-llm/results.db"
    assert cfg.cache_enabled is True
    assert cfg.cache_path == ".pytest-llm/cache.db"
    assert cfg.show_reasoning is False


def test_build_config_overrides():
    cfg = _build_config({"model": "gpt-4o", "provider": "openai", "default_threshold": "0.9"})
    assert cfg.model == "gpt-4o"
    assert cfg.provider == "openai"
    assert cfg.default_threshold == 0.9


def test_build_config_partial():
    cfg = _build_config({"n_samples": "3"})
    assert cfg.n_samples == 3
    assert cfg.model == "claude-sonnet-4-20250514"  # default preserved


def test_parse_bool_variants():
    assert _parse_bool("true") is True
    assert _parse_bool("True") is True
    assert _parse_bool("1") is True
    assert _parse_bool("yes") is True
    assert _parse_bool("false") is False
    assert _parse_bool("0") is False
    assert _parse_bool(True) is True
    assert _parse_bool(False) is False
    assert _parse_bool(1) is True
    assert _parse_bool(0) is False

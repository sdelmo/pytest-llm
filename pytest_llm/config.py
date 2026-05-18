from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LLMTestConfig:
    model: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    default_threshold: float = 0.7
    n_samples: int = 1
    temperature: float = 0.0
    db_path: str = ".pytest-llm/results.db"
    cache_enabled: bool = True
    cache_path: str = ".pytest-llm/cache.db"
    show_reasoning: bool = False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def load_config(pytest_config=None) -> LLMTestConfig:
    """Load config from pyproject.toml [tool.pytest-llm] or pytest.ini [pytest-llm]."""
    cfg: dict[str, Any] = {}

    # Try pyproject.toml first
    pyproject_path = _find_pyproject_toml(pytest_config)
    if pyproject_path:
        cfg.update(_load_from_pyproject(pyproject_path))

    # pytest.ini / pytest config overrides pyproject.toml
    if pytest_config is not None:
        cfg.update(_load_from_pytest_ini(pytest_config))

    return _build_config(cfg)


def _find_pyproject_toml(pytest_config=None) -> Path | None:
    if pytest_config is not None:
        root = Path(str(pytest_config.rootdir))
    else:
        root = Path.cwd()

    candidate = root / "pyproject.toml"
    if candidate.exists():
        return candidate
    return None


def _load_from_pyproject(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            return {}

    with open(path, "rb") as f:
        data = tomllib.load(f)

    return data.get("tool", {}).get("pytest-llm", {})


def _load_from_pytest_ini(pytest_config) -> dict[str, Any]:
    """Read [pytest-llm] section keys from pytest.ini-style config."""
    result: dict[str, Any] = {}
    keys = [
        "model", "provider", "default_threshold", "n_samples", "temperature",
        "db_path", "cache_enabled", "cache_path", "show_reasoning",
    ]
    for key in keys:
        ini_key = f"llm_{key}"
        try:
            value = pytest_config.getini(ini_key)
            if value not in (None, "", []):
                result[key] = value
        except (ValueError, KeyError):
            pass
    return result


def _build_config(raw: dict[str, Any]) -> LLMTestConfig:
    defaults = LLMTestConfig()
    return LLMTestConfig(
        model=raw.get("model", defaults.model),
        provider=raw.get("provider", defaults.provider),
        default_threshold=float(raw.get("default_threshold", defaults.default_threshold)),
        n_samples=int(raw.get("n_samples", defaults.n_samples)),
        temperature=float(raw.get("temperature", defaults.temperature)),
        db_path=raw.get("db_path", defaults.db_path),
        cache_enabled=_parse_bool(raw.get("cache_enabled", defaults.cache_enabled)),
        cache_path=raw.get("cache_path", defaults.cache_path),
        show_reasoning=_parse_bool(raw.get("show_reasoning", defaults.show_reasoning)),
    )

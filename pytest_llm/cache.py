from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pytest_llm.judge import JudgeResult


class JudgeCache:
    def __init__(self, cache_path: str) -> None:
        self._path = Path(cache_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    score REAL,
                    reasoning TEXT,
                    threshold REAL,
                    criteria TEXT,
                    output TEXT,
                    created_at TEXT
                )
            """)

    def make_key(self, output: str, criteria: str, context: str | None, model: str) -> str:
        # Model is part of the key because the same output can score differently across models
        payload = output + criteria + (context or "") + model
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> JudgeResult | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        score = row["score"]
        threshold = row["threshold"] if row["threshold"] is not None else 0.0
        return JudgeResult(
            score=score,
            reasoning=row["reasoning"],
            passed=score >= threshold,
            threshold=threshold,
            criteria=row["criteria"] or "",
            output=row["output"] or "",
        )

    def set(self, key: str, result: JudgeResult) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cache
                    (key, score, reasoning, threshold, criteria, output, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, result.score, result.reasoning, result.threshold,
                 result.criteria, result.output, created_at),
            )

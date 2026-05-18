from __future__ import annotations

import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pytest_llm.judge import JudgeResult


class ResultStore:
    def __init__(self, db_path: str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    test_node_id TEXT,
                    run_at TEXT,
                    git_commit TEXT,
                    score REAL,
                    passed INTEGER,
                    threshold REAL,
                    criteria TEXT,
                    output TEXT,
                    reasoning TEXT,
                    model TEXT,
                    duration_ms INTEGER
                )
            """)

    def save(self, test_node_id: str, result: JudgeResult, duration_ms: int, model: str = "") -> None:
        run_at = datetime.now(timezone.utc).isoformat()
        git_commit = _get_git_commit()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO results
                    (test_node_id, run_at, git_commit, score, passed, threshold,
                     criteria, output, reasoning, model, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    test_node_id,
                    run_at,
                    git_commit,
                    result.score,
                    1 if result.passed else 0,
                    result.threshold,
                    result.criteria,
                    result.output,
                    result.reasoning,
                    model,
                    duration_ms,
                ),
            )

    def get_history(self, test_node_id: str, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM results
                WHERE test_node_id = ?
                ORDER BY run_at DESC
                LIMIT ?
                """,
                (test_node_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_all_latest(self) -> list[dict]:
        """Return the most recent result for each distinct test_node_id."""
        # Subquery is needed because SQLite doesn't allow non-aggregated columns
        # in GROUP BY queries without this pattern.
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*
                FROM results r
                INNER JOIN (
                    SELECT test_node_id, MAX(run_at) AS max_run_at
                    FROM results
                    GROUP BY test_node_id
                ) latest
                ON r.test_node_id = latest.test_node_id
                   AND r.run_at = latest.max_run_at
                ORDER BY r.test_node_id
                """
            ).fetchall()
        return [dict(row) for row in rows]


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None

"""SQLite query log (data model: Query log entity)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    query_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    question TEXT NOT NULL,
    config_id TEXT NOT NULL,
    retrieved_ids TEXT NOT NULL,
    answer TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    cost_usd REAL NOT NULL
)
"""


class QueryLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute(SCHEMA)

    def log(
        self,
        *,
        question: str,
        config_id: str,
        retrieved_ids: list[str],
        answer: str,
        latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
    ) -> str:
        qid = uuid.uuid4().hex[:12]
        with sqlite3.connect(self.path) as c:
            c.execute(
                "INSERT INTO query_log VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    qid,
                    datetime.now(UTC).isoformat(),
                    question,
                    config_id,
                    json.dumps(retrieved_ids),
                    answer,
                    latency_ms,
                    tokens_in,
                    tokens_out,
                    cost_usd,
                ),
            )
        return qid

    def recent(self, n: int = 50) -> list[dict]:
        with sqlite3.connect(self.path) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM query_log ORDER BY ts DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) for r in rows]

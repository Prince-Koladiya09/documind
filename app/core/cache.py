"""Tiny SQLite key/value cache used for embeddings and LLM responses."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path


def sha256(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class SqliteCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v BLOB NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get_many(self, keys: list[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        if not keys:
            return out
        with self._conn() as c:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                q = ",".join("?" * len(batch))
                for k, v in c.execute(f"SELECT k, v FROM kv WHERE k IN ({q})", batch):  # noqa: S608
                    out[k] = v
        return out

    def get(self, key: str) -> bytes | None:
        return self.get_many([key]).get(key)

    def set_many(self, items: dict[str, bytes]) -> None:
        if not items:
            return
        with self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", list(items.items()))

    def set(self, key: str, value: bytes) -> None:
        self.set_many({key: value})

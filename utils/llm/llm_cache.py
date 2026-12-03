"""
Two-tier (in-memory + SQLite) deterministic response cache for LLM queries.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Optional


def _stable_hash(obj: dict) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable object."""
    serialized = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class LLMCache:
    """In-memory + SQLite cache keyed by ``(model, messages, params)``."""

    def __init__(
        self,
        enabled: bool = True,
        db_path: str = "llm_cache.db",
        store_prompts: bool = False,
    ) -> None:
        self.enabled = enabled
        self.store_prompts = store_prompts
        self.memory_cache: dict[str, str] = {}
        self._conn: Optional[sqlite3.Connection] = None
        if enabled:
            self._conn = sqlite3.connect(db_path)
            self._init_db()

    def _init_db(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS prompts (
                key TEXT PRIMARY KEY,
                prompt TEXT
            )
        """)
        self._conn.commit()

    def _make_key(self, model: str, messages: list[dict], params: Optional[dict] = None) -> str:
        # ``params`` holds the generation settings (e.g. max_new_tokens): the same
        # prompt under a different budget can give a different response, so it
        # must not share a cache entry.  Without params the key is as before.
        payload = {"model": model, "messages": messages}
        if params is not None:
            payload["params"] = params
        return _stable_hash(payload)

    def get(self, model: str, messages: list[dict], params: Optional[dict] = None) -> Optional[str]:
        if not self.enabled or self._conn is None:
            return None

        key = self._make_key(model, messages, params)
        if key in self.memory_cache:
            return self.memory_cache[key]

        row = self._conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.memory_cache[key] = row[0]
            return row[0]
        return None

    def set(self, model: str, messages: list[dict], value: str, params: Optional[dict] = None) -> None:
        if not self.enabled or self._conn is None:
            return

        key = self._make_key(model, messages, params)
        self.memory_cache[key] = value
        self._conn.execute(
            "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
            (key, value),
        )
        if self.store_prompts:
            self._conn.execute(
                "INSERT OR REPLACE INTO prompts (key, prompt) VALUES (?, ?)",
                (key, json.dumps(messages, ensure_ascii=False)),
            )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

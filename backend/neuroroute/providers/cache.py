"""SQLite-backed LLM response cache with namespace isolation, TTL, and eviction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ResponseCache:
    """Bounded SQLite cache keyed by sha256(provider, model, messages, params, namespace)."""

    def __init__(
        self,
        db_path: Path,
        enabled: bool = True,
        *,
        ttl_s: float | None = 86400.0,
        max_entries: int | None = 5000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be positive or None")
        if max_entries is not None and max_entries <= 0:
            raise ValueError("max_entries must be positive or None")
        self.db_path = db_path
        self.enabled = enabled
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock: Callable[[], float] = clock or time.time
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    resolved_model_family TEXT NOT NULL,
                    billing TEXT NOT NULL,
                    text TEXT NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    original_inference_latency_ms REAL NOT NULL,
                    cost_units REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    created_epoch REAL NOT NULL DEFAULT 0.0,
                    last_accessed_epoch REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(llm_cache)").fetchall()
            }
            now_epoch = self._clock()
            if "created_epoch" not in cols:
                conn.execute(
                    "ALTER TABLE llm_cache ADD COLUMN created_epoch REAL NOT NULL DEFAULT 0.0"
                )
                conn.execute(
                    "UPDATE llm_cache SET created_epoch = ? WHERE created_epoch = 0.0",
                    (now_epoch,),
                )
            if "last_accessed_epoch" not in cols:
                conn.execute(
                    "ALTER TABLE llm_cache ADD COLUMN last_accessed_epoch REAL NOT NULL DEFAULT 0.0"
                )
                conn.execute(
                    "UPDATE llm_cache SET last_accessed_epoch = ? WHERE last_accessed_epoch = 0.0",
                    (now_epoch,),
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_llm_cache_accessed "
                "ON llm_cache(last_accessed_epoch, cache_key)"
            )
            conn.commit()

    @staticmethod
    def make_key(
        provider: str,
        model_id: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        namespace: str = "default",
    ) -> str:
        """Compute deterministic sha256 cache key."""
        payload = json.dumps(
            {
                "provider": provider,
                "model_id": model_id,
                "messages": messages,
                "params": params,
                "namespace": namespace,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def purge_expired(self) -> int:
        """Remove entries whose TTL has elapsed. Returns number of removed rows."""
        if not self.enabled or self.ttl_s is None:
            return 0
        cutoff = self._clock() - self.ttl_s
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM llm_cache WHERE created_epoch <= ?",
                (cutoff,),
            )
            conn.commit()
            return int(cur.rowcount)

    def size(self) -> int:
        """Return current number of entries in the cache."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
            return int(row[0]) if row else 0

    def get(
        self,
        provider: str,
        model_id: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        namespace: str = "default",
    ) -> tuple[dict[str, Any] | None, float]:
        """Look up a cached response. Returns (record_or_None, lookup_latency_ms)."""
        if not self.enabled:
            return None, 0.0
        t0 = time.perf_counter()
        key = self.make_key(provider, model_id, messages, params, namespace)
        now_epoch = self._clock()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT text, tokens_in, tokens_out, original_inference_latency_ms,
                       cost_units, resolved_model_family, billing, provider, model_id,
                       created_epoch
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
            if row is not None and self.ttl_s is not None:
                created_epoch = float(row[9])
                if (now_epoch - created_epoch) >= self.ttl_s:
                    conn.execute("DELETE FROM llm_cache WHERE cache_key = ?", (key,))
                    conn.commit()
                    row = None
            if row is not None:
                conn.execute(
                    "UPDATE llm_cache SET last_accessed_epoch = ? WHERE cache_key = ?",
                    (now_epoch, key),
                )
                conn.commit()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if row is None:
            return None, elapsed_ms
        return (
            {
                "text": row[0],
                "tokens_in": row[1],
                "tokens_out": row[2],
                "original_inference_latency_ms": row[3],
                "cost_units": row[4],
                "resolved_model_family": row[5],
                "billing": row[6],
                "provider": row[7],
                "resolved_model_id": row[8],
            },
            elapsed_ms,
        )

    def put(
        self,
        provider: str,
        model_id: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        namespace: str,
        *,
        resolved_model_family: str,
        billing: str,
        text: str,
        tokens_in: int,
        tokens_out: int,
        original_inference_latency_ms: float,
        cost_units: float,
    ) -> None:
        """Store a response in the cache, enforcing TTL and deterministic LRU eviction."""
        if not self.enabled:
            return
        key = self.make_key(provider, model_id, messages, params, namespace)
        now_epoch = self._clock()
        now_iso = datetime.fromtimestamp(now_epoch, tz=UTC).isoformat()
        with self._lock, self._connect() as conn:
            if self.ttl_s is not None:
                cutoff = now_epoch - self.ttl_s
                conn.execute(
                    "DELETE FROM llm_cache WHERE created_epoch <= ?",
                    (cutoff,),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, namespace, provider, model_id, resolved_model_family,
                    billing, text, tokens_in, tokens_out,
                    original_inference_latency_ms, cost_units, created_at,
                    created_epoch, last_accessed_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    namespace,
                    provider,
                    model_id,
                    resolved_model_family,
                    billing,
                    text,
                    tokens_in,
                    tokens_out,
                    original_inference_latency_ms,
                    cost_units,
                    now_iso,
                    now_epoch,
                    now_epoch,
                ),
            )
            if self.max_entries is not None:
                row = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
                total = int(row[0]) if row else 0
                overflow = total - self.max_entries
                if overflow > 0:
                    conn.execute(
                        """
                        DELETE FROM llm_cache
                        WHERE cache_key IN (
                            SELECT cache_key FROM llm_cache
                            ORDER BY last_accessed_epoch ASC, cache_key ASC
                            LIMIT ?
                        )
                        """,
                        (overflow,),
                    )
            conn.commit()

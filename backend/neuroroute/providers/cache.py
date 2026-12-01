"""SQLite-backed LLM response cache with per-namespace isolation (Section 3, 12AE)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ResponseCache:
    """SQLite cache keyed by sha256(provider, model, messages, params, namespace)."""

    def __init__(self, db_path: Path, enabled: bool = True) -> None:
        self.db_path = db_path
        self.enabled = enabled
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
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
                    created_at TEXT NOT NULL
                )
                """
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
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT text, tokens_in, tokens_out, original_inference_latency_ms,
                       cost_units, resolved_model_family, billing, provider, model_id
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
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
        """Store a response in the cache."""
        if not self.enabled:
            return
        key = self.make_key(provider, model_id, messages, params, namespace)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, namespace, provider, model_id, resolved_model_family,
                    billing, text, tokens_in, tokens_out,
                    original_inference_latency_ms, cost_units, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    now,
                ),
            )
            conn.commit()

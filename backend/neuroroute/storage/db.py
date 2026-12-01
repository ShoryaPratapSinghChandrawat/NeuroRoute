"""SQLite persistence layer for runs, node_results, llm_cache, and eval_runs (Phase 1 Task 9)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neuroroute.core.schemas import QueryResponse


class RunStore:
    """SQLite database storing requests, per-node traces, cache, and eval runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    request_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    low_confidence INTEGER NOT NULL,
                    estimated_correctness_score REAL NOT NULL,
                    provider_mode TEXT NOT NULL,
                    artifact_status TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    relative_cost_units REAL NOT NULL,
                    request_wall_clock_ms REAL NOT NULL,
                    accumulated_attempt_latency_ms REAL NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS node_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    component TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    cost_units REAL NOT NULL,
                    node_wall_clock_ms REAL NOT NULL,
                    provider TEXT,
                    resolved_model_id TEXT,
                    resolved_model_family TEXT,
                    cache_hit INTEGER NOT NULL,
                    node_json TEXT NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES runs(request_id)
                )
                """
            )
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    provider_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run(self, query: str, response: QueryResponse) -> None:
        """Persist a QueryResponse and all of its NodeResults."""
        now = datetime.now(UTC).isoformat()
        resp_json = response.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    request_id, mode, query, answer, abstained, low_confidence,
                    estimated_correctness_score, provider_mode, artifact_status,
                    verification_status, relative_cost_units, request_wall_clock_ms,
                    accumulated_attempt_latency_ms, response_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.request_id,
                    response.mode,
                    query,
                    response.answer,
                    int(response.abstained),
                    int(response.low_confidence),
                    response.estimated_correctness_score,
                    response.provider_mode,
                    response.artifact_status.value,
                    response.verification_status,
                    response.totals.relative_cost_units,
                    response.totals.request_wall_clock_ms,
                    response.totals.accumulated_attempt_latency_ms,
                    resp_json,
                    now,
                ),
            )
            conn.execute("DELETE FROM node_results WHERE request_id = ?", (response.request_id,))
            for node in response.trace:
                conn.execute(
                    """
                    INSERT INTO node_results (
                        request_id, node_id, type, component, status, tokens_in,
                        tokens_out, cost_units, node_wall_clock_ms, provider,
                        resolved_model_id, resolved_model_family, cache_hit, node_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        response.request_id,
                        node.node_id,
                        node.type,
                        node.component,
                        node.status,
                        node.tokens_in,
                        node.tokens_out,
                        node.cost_units,
                        node.node_wall_clock_ms,
                        node.provider,
                        node.resolved_model_id,
                        node.resolved_model_family,
                        int(node.cache_hit),
                        node.model_dump_json(),
                    ),
                )
            conn.commit()

    def get_run(self, request_id: str) -> dict[str, Any] | None:
        """Retrieve a full persisted run by request_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT query, response_json, created_at FROM runs WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["response_json"])
        data["query"] = row["query"]
        data["created_at"] = row["created_at"]
        return data

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent runs (summary fields)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT request_id, mode, query, abstained, low_confidence,
                       estimated_correctness_score, provider_mode, artifact_status,
                       verification_status, relative_cost_units, request_wall_clock_ms,
                       accumulated_attempt_latency_ms, created_at
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

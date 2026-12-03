"""SQLite persistence layer for runs, node_results, llm_cache, and eval_runs (Phase 1 Task 9)."""

from __future__ import annotations

import json
import sqlite3
import uuid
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workload_collections (
                    collection_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    categories_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    records_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workload_replay_runs (
                    replay_id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    collection_hash TEXT NOT NULL,
                    provider_mode TEXT NOT NULL,
                    execution_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    candidate_modes_json TEXT NOT NULL,
                    workload_count INTEGER NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routing_policies (
                    policy_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    is_baseline INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routing_policy_versions (
                    policy_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    parent_version INTEGER,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (policy_id, version),
                    FOREIGN KEY (policy_id) REFERENCES routing_policies(policy_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS promotion_gate_configs (
                    gate_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    collection_hash TEXT NOT NULL,
                    routing_strategy TEXT NOT NULL,
                    baseline_policy_id TEXT NOT NULL,
                    baseline_version INTEGER NOT NULL,
                    baseline_hash TEXT NOT NULL,
                    candidate_policy_id TEXT NOT NULL,
                    candidate_version INTEGER NOT NULL,
                    candidate_hash TEXT NOT NULL,
                    provider_mode TEXT NOT NULL,
                    execution_kind TEXT NOT NULL,
                    workload_count INTEGER NOT NULL,
                    overall_gate_status TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_audit_events (
                    event_id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    previous_state TEXT NOT NULL,
                    new_state TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    evaluation_id TEXT,
                    rollout_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollouts (
                    rollout_id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    rollout_pct INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollout_simulations (
                    simulation_id TEXT PRIMARY KEY,
                    rollout_id TEXT NOT NULL,
                    overall_gate_status TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollout_events (
                    event_id TEXT PRIMARY KEY,
                    rollout_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_approvals (
                    approval_id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    source_evaluation_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_approval_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    approval_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    status TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_job_events (
                    event_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollout_telemetry_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    rollout_id TEXT NOT NULL,
                    simulation_id TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS regression_alerts (
                    alert_id TEXT PRIMARY KEY,
                    rollout_id TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    alert_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS regression_alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_cap_plans (
                    plan_id TEXT PRIMARY KEY,
                    source_evaluation_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_cap_plan_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_scenario_reports (
                    report_id TEXT PRIMARY KEY,
                    source_evaluation_id TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_scenario_report_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_benchmark_reports (
                    report_id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    baseline_policy_id TEXT NOT NULL,
                    routing_strategy TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_benchmark_report_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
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

    # ---- Workload Lab persistence ----

    def save_workload_collection(self, collection: dict[str, Any]) -> None:
        """Persist a validated workload collection."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workload_collections (
                    collection_id, name, description, content_sha256, record_count,
                    is_sample, categories_json, metadata_json, records_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    collection["collection_id"],
                    collection["name"],
                    collection.get("description", ""),
                    collection["content_sha256"],
                    int(collection["record_count"]),
                    int(bool(collection.get("is_sample", False))),
                    json.dumps(collection.get("categories", {})),
                    json.dumps(collection.get("metadata", {})),
                    json.dumps(collection["records"]),
                    collection["created_at"],
                    collection["updated_at"],
                ),
            )
            conn.commit()

    def list_workload_collections(self) -> list[dict[str, Any]]:
        """List saved workload collections (summary fields)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT collection_id, name, description, content_sha256, record_count,
                       is_sample, categories_json, metadata_json, created_at, updated_at
                FROM workload_collections
                ORDER BY created_at DESC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "collection_id": r["collection_id"],
                    "name": r["name"],
                    "description": r["description"],
                    "content_sha256": r["content_sha256"],
                    "record_count": r["record_count"],
                    "is_sample": bool(r["is_sample"]),
                    "categories": json.loads(r["categories_json"]),
                    "metadata": json.loads(r["metadata_json"]),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        return out

    def get_workload_collection(self, collection_id: str) -> dict[str, Any] | None:
        """Retrieve a full workload collection including records."""
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT collection_id, name, description, content_sha256, record_count,
                       is_sample, categories_json, metadata_json, records_json,
                       created_at, updated_at
                FROM workload_collections
                WHERE collection_id = ?
                """,
                (collection_id,),
            ).fetchone()
        if r is None:
            return None
        return {
            "collection_id": r["collection_id"],
            "name": r["name"],
            "description": r["description"],
            "content_sha256": r["content_sha256"],
            "record_count": r["record_count"],
            "is_sample": bool(r["is_sample"]),
            "categories": json.loads(r["categories_json"]),
            "metadata": json.loads(r["metadata_json"]),
            "records": json.loads(r["records_json"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def delete_workload_collection(self, collection_id: str) -> bool:
        """Delete a workload collection by ID."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM workload_collections WHERE collection_id = ?",
                (collection_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def save_replay_run(self, replay_detail: dict[str, Any]) -> None:
        """Persist a completed or partially-failed replay run."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workload_replay_runs (
                    replay_id, collection_id, collection_name, collection_hash,
                    provider_mode, execution_kind, status, candidate_modes_json,
                    workload_count, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    replay_detail["replay_id"],
                    replay_detail["collection_id"],
                    replay_detail["collection_name"],
                    replay_detail["collection_hash"],
                    replay_detail["provider_mode"],
                    replay_detail["execution_kind"],
                    replay_detail["status"],
                    json.dumps(replay_detail["candidate_modes"]),
                    int(replay_detail["workload_count"]),
                    json.dumps(replay_detail),
                    replay_detail["created_at"],
                ),
            )
            conn.commit()

    def list_replay_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List historical replay runs (summary fields)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT replay_id, collection_id, collection_name, collection_hash,
                       provider_mode, execution_kind, status, candidate_modes_json,
                       workload_count, created_at
                FROM workload_replay_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "replay_id": r["replay_id"],
                    "collection_id": r["collection_id"],
                    "collection_name": r["collection_name"],
                    "collection_hash": r["collection_hash"],
                    "provider_mode": r["provider_mode"],
                    "execution_kind": r["execution_kind"],
                    "status": r["status"],
                    "candidate_modes": json.loads(r["candidate_modes_json"]),
                    "workload_count": r["workload_count"],
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_replay_run(self, replay_id: str) -> dict[str, Any] | None:
        """Retrieve a full persisted replay run."""
        with self._connect() as conn:
            r = conn.execute(
                "SELECT detail_json FROM workload_replay_runs WHERE replay_id = ?",
                (replay_id,),
            ).fetchone()
        if r is None:
            return None
        return json.loads(r["detail_json"])

    # ---- Policy Intelligence persistence ----

    def save_policy(
        self,
        policy_id: str,
        name: str,
        description: str,
        *,
        is_baseline: bool,
        created_at: str,
        updated_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO routing_policies (
                    policy_id, name, description, is_baseline, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (policy_id, name, description, int(is_baseline), created_at, updated_at),
            )
            conn.commit()

    def save_policy_version(self, ver: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO routing_policy_versions (
                    policy_id, version, parent_version, name, description,
                    parameters_json, content_sha256, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ver["policy_id"],
                    int(ver["version"]),
                    ver.get("parent_version"),
                    ver["name"],
                    ver.get("description", ""),
                    json.dumps(ver["parameters"]),
                    ver["content_sha256"],
                    ver["status"],
                    ver["created_at"],
                ),
            )
            conn.execute(
                "UPDATE routing_policies SET updated_at = ? WHERE policy_id = ?",
                (ver["created_at"], ver["policy_id"]),
            )
            conn.commit()

    def mark_policy_version_evaluated(self, policy_id: str, version: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE routing_policy_versions
                SET status = 'evaluated'
                WHERE policy_id = ? AND version = ? AND status = 'draft'
                """,
                (policy_id, int(version)),
            )
            conn.commit()

    def list_policies(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.policy_id, p.name, p.description, p.is_baseline,
                       p.created_at, p.updated_at,
                       v.version AS latest_version,
                       v.status AS latest_status,
                       v.content_sha256 AS latest_hash,
                       (SELECT COUNT(*) FROM routing_policy_versions pv
                        WHERE pv.policy_id = p.policy_id) AS version_count
                FROM routing_policies p
                JOIN routing_policy_versions v
                  ON v.policy_id = p.policy_id
                 AND v.version = (
                     SELECT MAX(version) FROM routing_policy_versions
                     WHERE policy_id = p.policy_id
                 )
                ORDER BY p.is_baseline DESC, p.updated_at DESC
                """
            ).fetchall()
        return [
            {
                "policy_id": r["policy_id"],
                "name": r["name"],
                "description": r["description"],
                "is_baseline": bool(r["is_baseline"]),
                "latest_version": int(r["latest_version"]),
                "latest_status": r["latest_status"],
                "latest_hash": r["latest_hash"],
                "version_count": int(r["version_count"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def get_policy_versions(self, policy_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT policy_id, version, parent_version, name, description,
                       parameters_json, content_sha256, status, created_at
                FROM routing_policy_versions
                WHERE policy_id = ?
                ORDER BY version ASC
                """,
                (policy_id,),
            ).fetchall()
        return [
            {
                "policy_id": r["policy_id"],
                "version": int(r["version"]),
                "parent_version": r["parent_version"],
                "name": r["name"],
                "description": r["description"],
                "parameters": json.loads(r["parameters_json"]),
                "content_sha256": r["content_sha256"],
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_policy_version(self, policy_id: str, version: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT policy_id, version, parent_version, name, description,
                       parameters_json, content_sha256, status, created_at
                FROM routing_policy_versions
                WHERE policy_id = ? AND version = ?
                """,
                (policy_id, int(version)),
            ).fetchone()
        if r is None:
            return None
        return {
            "policy_id": r["policy_id"],
            "version": int(r["version"]),
            "parent_version": r["parent_version"],
            "name": r["name"],
            "description": r["description"],
            "parameters": json.loads(r["parameters_json"]),
            "content_sha256": r["content_sha256"],
            "status": r["status"],
            "created_at": r["created_at"],
        }

    def get_policy(self, policy_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            p = conn.execute(
                """
                SELECT policy_id, name, description, is_baseline, created_at, updated_at
                FROM routing_policies
                WHERE policy_id = ?
                """,
                (policy_id,),
            ).fetchone()
        if p is None:
            return None
        versions = self.get_policy_versions(policy_id)
        if not versions:
            return None
        latest = versions[-1]
        return {
            "policy_id": p["policy_id"],
            "name": p["name"],
            "description": p["description"],
            "is_baseline": bool(p["is_baseline"]),
            "latest_version": latest["version"],
            "latest_status": latest["status"],
            "latest_hash": latest["content_sha256"],
            "version_count": len(versions),
            "created_at": p["created_at"],
            "updated_at": p["updated_at"],
            "versions": versions,
        }

    def delete_draft_policy(self, policy_id: str) -> tuple[bool, str]:
        """Delete a draft-only non-baseline policy without deleting historical evaluations."""
        policy = self.get_policy(policy_id)
        if policy is None:
            return False, "not_found"
        if policy["is_baseline"]:
            return False, "cannot_delete_baseline"
        if any(v["status"] != "draft" for v in policy["versions"]):
            return False, "cannot_delete_evaluated_policy"
        with self._connect() as conn:
            conn.execute("DELETE FROM routing_policy_versions WHERE policy_id = ?", (policy_id,))
            conn.execute("DELETE FROM routing_policies WHERE policy_id = ?", (policy_id,))
            conn.commit()
        return True, "deleted"

    def save_promotion_gate(self, gate: dict[str, Any], created_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO promotion_gate_configs (
                    gate_id, name, config_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (gate["gate_id"], gate["name"], json.dumps(gate), created_at),
            )
            conn.commit()

    def list_promotion_gates(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT config_json FROM promotion_gate_configs ORDER BY created_at DESC"
            ).fetchall()
        return [json.loads(r["config_json"]) for r in rows]

    def get_promotion_gate(self, gate_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT config_json FROM promotion_gate_configs WHERE gate_id = ?",
                (gate_id,),
            ).fetchone()
        return json.loads(r["config_json"]) if r is not None else None

    def save_policy_evaluation(self, detail: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO policy_evaluations (
                    evaluation_id, collection_id, collection_name, collection_hash,
                    routing_strategy, baseline_policy_id, baseline_version, baseline_hash,
                    candidate_policy_id, candidate_version, candidate_hash,
                    provider_mode, execution_kind, workload_count,
                    overall_gate_status, recommendation, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detail["evaluation_id"],
                    detail["collection_id"],
                    detail["collection_name"],
                    detail["collection_hash"],
                    detail["routing_strategy"],
                    detail["baseline_policy_id"],
                    int(detail["baseline_version"]),
                    detail["baseline_hash"],
                    detail["candidate_policy_id"],
                    int(detail["candidate_version"]),
                    detail["candidate_hash"],
                    detail["provider_mode"],
                    detail["execution_kind"],
                    int(detail["workload_count"]),
                    detail["overall_gate_status"],
                    detail["recommendation"],
                    json.dumps(detail),
                    detail["created_at"],
                ),
            )
            conn.commit()

    def list_policy_evaluations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT evaluation_id, collection_id, collection_name, collection_hash,
                       routing_strategy, baseline_policy_id, baseline_version, baseline_hash,
                       candidate_policy_id, candidate_version, candidate_hash,
                       provider_mode, execution_kind, workload_count,
                       overall_gate_status, recommendation, created_at
                FROM policy_evaluations
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_policy_evaluation(self, evaluation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT detail_json FROM policy_evaluations WHERE evaluation_id = ?",
                (evaluation_id,),
            ).fetchone()
        return json.loads(r["detail_json"]) if r is not None else None

    # ---- Sprint 3: Lifecycle Audit & Controlled Rollouts persistence ----

    def transition_policy_version_atomic(
        self,
        *,
        policy_id: str,
        version: int,
        new_status: str,
        audit_event: dict[str, Any],
    ) -> None:
        """Atomically update policy version status and append immutable audit event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE routing_policy_versions
                SET status = ?
                WHERE policy_id = ? AND version = ?
                """,
                (new_status, policy_id, int(version)),
            )
            conn.execute(
                """
                INSERT INTO policy_audit_events (
                    event_id, policy_id, version, previous_state, new_state,
                    actor, reason, evaluation_id, rollout_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_event["event_id"],
                    audit_event["policy_id"],
                    int(audit_event["version"]),
                    audit_event["previous_state"],
                    audit_event["new_state"],
                    audit_event["actor"],
                    audit_event["reason"],
                    audit_event.get("evaluation_id"),
                    audit_event.get("rollout_id"),
                    audit_event["created_at"],
                ),
            )
            conn.commit()

    def list_policy_audit_events(
        self,
        policy_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if policy_id:
                rows = conn.execute(
                    """
                    SELECT event_id, policy_id, version, previous_state, new_state,
                           actor, reason, evaluation_id, rollout_id, created_at
                    FROM policy_audit_events
                    WHERE policy_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (policy_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT event_id, policy_id, version, previous_state, new_state,
                           actor, reason, evaluation_id, rollout_id, created_at
                    FROM policy_audit_events
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_rollout_with_event(
        self,
        rollout: dict[str, Any],
        event: dict[str, Any],
    ) -> None:
        """Atomically save rollout state and append timeline event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO rollouts (
                    rollout_id, policy_id, policy_version, status, rollout_pct,
                    record_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rollout["rollout_id"],
                    rollout["policy_id"],
                    int(rollout["policy_version"]),
                    rollout["status"],
                    int(rollout["rollout_pct"]),
                    json.dumps(rollout),
                    rollout["created_at"],
                    rollout["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO rollout_events (
                    event_id, rollout_id, event_type, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["rollout_id"],
                    event["event_type"],
                    json.dumps(event),
                    event["created_at"],
                ),
            )
            conn.commit()

    def save_rollout_simulation(
        self,
        simulation: dict[str, Any],
        updated_rollout: dict[str, Any],
        event: dict[str, Any],
    ) -> None:
        """Atomically save simulation result, updated rollout state, and timeline event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO rollout_simulations (
                    simulation_id, rollout_id, overall_gate_status, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    simulation["simulation_id"],
                    simulation["rollout_id"],
                    simulation["overall_gate_status"],
                    json.dumps(simulation),
                    simulation["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO rollouts (
                    rollout_id, policy_id, policy_version, status, rollout_pct,
                    record_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    updated_rollout["rollout_id"],
                    updated_rollout["policy_id"],
                    int(updated_rollout["policy_version"]),
                    updated_rollout["status"],
                    int(updated_rollout["rollout_pct"]),
                    json.dumps(updated_rollout),
                    updated_rollout["created_at"],
                    updated_rollout["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO rollout_events (
                    event_id, rollout_id, event_type, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["rollout_id"],
                    event["event_type"],
                    json.dumps(event),
                    event["created_at"],
                ),
            )
            conn.commit()

    def list_rollouts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT record_json FROM rollouts
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def get_rollout(self, rollout_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT record_json FROM rollouts WHERE rollout_id = ?",
                (rollout_id,),
            ).fetchone()
        return json.loads(r["record_json"]) if r is not None else None

    def list_rollout_events(self, rollout_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_json FROM rollout_events
                WHERE rollout_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (rollout_id, limit),
            ).fetchall()
        return [json.loads(r["event_json"]) for r in rows]

    def get_latest_rollout_simulation(self, rollout_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT detail_json FROM rollout_simulations
                WHERE rollout_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (rollout_id,),
            ).fetchone()
        return json.loads(r["detail_json"]) if r is not None else None

    def list_rollout_simulations(self, rollout_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT detail_json FROM rollout_simulations
                WHERE rollout_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (rollout_id, limit),
            ).fetchall()
        return [json.loads(r["detail_json"]) for r in rows]

    # ---- Sprint 4: Unified Atomic Rollout+Policy Transitions, Approvals, Jobs, Telemetry ----

    def _verify_approval_binding_tx(
        self,
        conn: sqlite3.Connection,
        *,
        required_approval_id: str,
        rollout: dict[str, Any],
        expected_collection_hash: str | None = None,
    ) -> tuple[str, str]:
        """Verify active approval and full immutable evidence binding inside BEGIN IMMEDIATE.

        Returns `(code, detail)` where `code` is one of:
        `ok`, `missing_approval`, `revoked_approval`, `evidence_mismatch`.
        """
        if not required_approval_id:
            return "missing_approval", "Operator approval_id is mandatory."
        if rollout.get("approval_id") != required_approval_id:
            return (
                "evidence_mismatch",
                f"Rollout approval_id '{rollout.get('approval_id')}' does not match "
                f"required '{required_approval_id}'.",
            )
        appr_row = conn.execute(
            "SELECT decision, record_json FROM policy_approvals WHERE approval_id = ?",
            (required_approval_id,),
        ).fetchone()
        if appr_row is None:
            return "missing_approval", f"Approval '{required_approval_id}' not found."
        if appr_row["decision"] != "approved":
            return (
                "revoked_approval",
                f"Approval '{required_approval_id}' is not active "
                f"(decision='{appr_row['decision']}').",
            )
        appr = json.loads(appr_row["record_json"])
        # Sprint 8: Always read authoritative collection hash inside BEGIN IMMEDIATE
        col_row = conn.execute(
            "SELECT content_sha256 FROM workload_collections WHERE collection_id = ?",
            (rollout["collection_id"],),
        ).fetchone()
        if col_row is None:
            return (
                "evidence_mismatch",
                f"Workload collection '{rollout['collection_id']}' not found inside transaction.",
            )
        db_col_hash = col_row["content_sha256"]
        if expected_collection_hash is not None and expected_collection_hash != db_col_hash:
            return (
                "evidence_mismatch",
                "Workload collection hash changed between service read and transaction entry.",
            )
        if (
            appr.get("source_evaluation_id") != rollout["source_evaluation_id"]
            or appr.get("policy_id") != rollout["policy_id"]
            or int(appr.get("policy_version", -1)) != int(rollout["policy_version"])
            or appr.get("policy_hash") != rollout["policy_hash"]
            or appr.get("baseline_policy_id") != rollout["fallback_policy_id"]
            or int(appr.get("baseline_version", -1)) != int(rollout["fallback_policy_version"])
            or appr.get("baseline_hash") != rollout["fallback_policy_hash"]
            or appr.get("collection_id") != rollout["collection_id"]
            or appr.get("collection_hash") != db_col_hash
            or appr.get("routing_strategy") != rollout["routing_strategy"]
            or appr.get("execution_kind") != "simulated_mock"
            or appr.get("gate_status") != "PASS"
        ):
            return (
                "evidence_mismatch",
                "Approval evidence does not match persisted rollout parameters inside transaction.",
            )
        return "ok", ""

    def execute_rollout_transition_atomic(
        self,
        *,
        expected_rollout_status: str,
        updated_rollout: dict[str, Any],
        rollout_event: dict[str, Any],
        policy_new_status: str | None = None,
        policy_audit_event: dict[str, Any] | None = None,
        required_approval_id: str | None = None,
        conflict_out: dict[str, str] | None = None,
    ) -> bool:
        """Compare-and-swap rollout state + full approval/evidence check + policy lifecycle."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if required_approval_id is not None:
                row = conn.execute(
                    "SELECT record_json FROM rollouts WHERE rollout_id = ?",
                    (updated_rollout["rollout_id"],),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    if conflict_out is not None:
                        conflict_out["code"] = "concurrent_state_change"
                        conflict_out["detail"] = "Rollout not found."
                    return False
                persisted_rollout = json.loads(row["record_json"])
                code, detail = self._verify_approval_binding_tx(
                    conn,
                    required_approval_id=required_approval_id,
                    rollout=persisted_rollout,
                )
                if code != "ok":
                    conn.rollback()
                    if conflict_out is not None:
                        conflict_out["code"] = code
                        conflict_out["detail"] = detail
                    return False
            cur = conn.execute(
                """
                UPDATE rollouts
                SET status = ?, rollout_pct = ?, record_json = ?, updated_at = ?
                WHERE rollout_id = ? AND status = ?
                """,
                (
                    updated_rollout["status"],
                    int(updated_rollout["rollout_pct"]),
                    json.dumps(updated_rollout),
                    updated_rollout["updated_at"],
                    updated_rollout["rollout_id"],
                    expected_rollout_status,
                ),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return False

            conn.execute(
                """
                INSERT INTO rollout_events (
                    event_id, rollout_id, event_type, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rollout_event["event_id"],
                    rollout_event["rollout_id"],
                    rollout_event["event_type"],
                    json.dumps(rollout_event),
                    rollout_event["created_at"],
                ),
            )
            if policy_new_status is not None and policy_audit_event is not None:
                conn.execute(
                    """
                    UPDATE routing_policy_versions
                    SET status = ?
                    WHERE policy_id = ? AND version = ?
                    """,
                    (
                        policy_new_status,
                        updated_rollout["policy_id"],
                        int(updated_rollout["policy_version"]),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO policy_audit_events (
                        event_id, policy_id, version, previous_state, new_state,
                        actor, reason, evaluation_id, rollout_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        policy_audit_event["event_id"],
                        policy_audit_event["policy_id"],
                        int(policy_audit_event["version"]),
                        policy_audit_event["previous_state"],
                        policy_audit_event["new_state"],
                        policy_audit_event["actor"],
                        policy_audit_event["reason"],
                        policy_audit_event.get("evaluation_id"),
                        policy_audit_event.get("rollout_id"),
                        policy_audit_event["created_at"],
                    ),
                )
            conn.commit()
            return True

    def save_policy_approval(
        self,
        record: dict[str, Any],
        *,
        event_type: str,
        actor: str,
        reason: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO policy_approvals (
                    approval_id, policy_id, policy_version, source_evaluation_id,
                    decision, record_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["approval_id"],
                    record["policy_id"],
                    int(record["policy_version"]),
                    record["source_evaluation_id"],
                    record["decision"],
                    json.dumps(record),
                    record["created_at"],
                    record["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO policy_approval_events (
                    approval_id, event_type, actor, reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (record["approval_id"], event_type, actor, reason, record["updated_at"]),
            )
            conn.commit()

    def get_policy_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT record_json FROM policy_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        return json.loads(r["record_json"]) if r is not None else None

    def list_policy_approvals(
        self,
        policy_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if policy_id:
                rows = conn.execute(
                    """
                    SELECT record_json FROM policy_approvals
                    WHERE policy_id = ?
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (policy_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT record_json FROM policy_approvals ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def create_evaluation_job(self, record: dict[str, Any]) -> None:
        import uuid

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO evaluation_jobs (
                    job_id, job_type, idempotency_key, status, record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["job_id"],
                    record["job_type"],
                    record.get("idempotency_key"),
                    record["status"],
                    json.dumps(record),
                    record["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    record["job_id"],
                    record["status"],
                    record["current_stage"],
                    "Job queued.",
                    record["created_at"],
                ),
            )
            conn.commit()

    def get_evaluation_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return json.loads(r["record_json"]) if r is not None else None

    def get_evaluation_job_by_idempotency_key(self, key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT record_json FROM evaluation_jobs WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
        return json.loads(r["record_json"]) if r is not None else None

    def list_evaluation_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM evaluation_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def claim_evaluation_job(self, job_id: str) -> bool:
        import uuid

        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            r = conn.execute(
                "SELECT record_json FROM evaluation_jobs WHERE job_id = ? AND status = 'queued'",
                (job_id,),
            ).fetchone()
            if r is None:
                conn.rollback()
                return False
            rec = json.loads(r["record_json"])
            rec["status"] = "running"
            rec["current_stage"] = "claimed"
            rec["attempt_count"] = int(rec.get("attempt_count", 0)) + 1
            rec["started_at"] = now_iso
            cur = conn.execute(
                """
                UPDATE evaluation_jobs SET status = 'running', record_json = ?
                WHERE job_id = ? AND status = 'queued'
                """,
                (json.dumps(rec), job_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return False
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    job_id,
                    "running",
                    "claimed",
                    "Job claimed by single-process worker.",
                    now_iso,
                ),
            )
            conn.commit()
            return True

    def update_evaluation_job_status(
        self,
        *,
        job_id: str,
        status: str,
        progress_pct: int,
        stage: str,
        message: str,
        result_ref_id: str | None = None,
        result_ref_type: str | None = None,
        error_code: str | None = None,
        error_detail: str | None = None,
        completed_at: str | None = None,
    ) -> dict[str, Any] | None:
        import uuid

        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            r = conn.execute(
                "SELECT record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if r is None:
                conn.rollback()
                return None
            rec = json.loads(r["record_json"])
            rec["status"] = status
            rec["progress_pct"] = progress_pct
            rec["current_stage"] = stage
            if result_ref_id is not None:
                rec["result_ref_id"] = result_ref_id
            if result_ref_type is not None:
                rec["result_ref_type"] = result_ref_type
            if error_code is not None:
                rec["error_code"] = error_code
            if error_detail is not None:
                rec["error_detail"] = error_detail
            if completed_at is not None:
                rec["completed_at"] = completed_at
            conn.execute(
                "UPDATE evaluation_jobs SET status = ?, record_json = ? WHERE job_id = ?",
                (status, json.dumps(rec), job_id),
            )
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (f"jev_{uuid.uuid4().hex[:12]}", job_id, status, stage, message, now_iso),
            )
            conn.commit()
            return rec

    def mark_running_jobs_interrupted(self) -> int:
        import uuid

        now_iso = datetime.now(UTC).isoformat()
        count = 0
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT job_id, record_json FROM evaluation_jobs WHERE status = 'running'"
            ).fetchall()
            for r in rows:
                rec = json.loads(r["record_json"])
                rec["status"] = "interrupted"
                rec["current_stage"] = "interrupted"
                rec["completed_at"] = now_iso
                rec["error_code"] = "worker_restarted"
                rec["error_detail"] = "Job was running when worker process restarted."
                conn.execute(
                    "UPDATE evaluation_jobs SET status = 'interrupted', "
                    "record_json = ? WHERE job_id = ?",
                    (json.dumps(rec), r["job_id"]),
                )
                conn.execute(
                    """
                    INSERT INTO evaluation_job_events (
                        event_id, job_id, status, stage, message, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"jev_{uuid.uuid4().hex[:12]}",
                        r["job_id"],
                        "interrupted",
                        "interrupted",
                        "Marked interrupted on worker restart.",
                        now_iso,
                    ),
                )
                count += 1
            conn.commit()
        return count

    def list_evaluation_job_events(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, job_id, status, stage, message, created_at
                FROM evaluation_job_events
                WHERE job_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_telemetry_snapshot(self, snapshot: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rollout_telemetry_snapshots (
                    snapshot_id, rollout_id, simulation_id, snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    snapshot["snapshot_id"],
                    snapshot["rollout_id"],
                    snapshot["simulation_id"],
                    json.dumps(snapshot),
                    snapshot["created_at"],
                ),
            )
            conn.commit()

    def list_telemetry_snapshots(self, rollout_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT snapshot_json FROM rollout_telemetry_snapshots
                WHERE rollout_id = ?
                ORDER BY created_at ASC, rowid ASC
                LIMIT ?
                """,
                (rollout_id, limit),
            ).fetchall()
        return [json.loads(r["snapshot_json"]) for r in rows]

    def has_open_alert(self, dedup_key: str) -> bool:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT 1 FROM regression_alerts
                WHERE dedup_key = ? AND status IN ('open', 'acknowledged')
                LIMIT 1
                """,
                (dedup_key,),
            ).fetchone()
        return r is not None

    def save_regression_alert(
        self,
        alert: dict[str, Any],
        *,
        event_type: str,
        actor: str,
        note: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR REPLACE INTO regression_alerts (
                    alert_id, rollout_id, dedup_key, status, alert_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert["alert_id"],
                    alert["rollout_id"],
                    alert["dedup_key"],
                    alert["status"],
                    json.dumps(alert),
                    alert["created_at"],
                    alert["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO regression_alert_events (
                    alert_id, event_type, actor, note, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (alert["alert_id"], event_type, actor, note, alert["updated_at"]),
            )
            conn.commit()

    def get_regression_alert(self, alert_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT alert_json FROM regression_alerts WHERE alert_id = ?",
                (alert_id,),
            ).fetchone()
        return json.loads(r["alert_json"]) if r is not None else None

    def update_regression_alert_status(
        self,
        alert: dict[str, Any],
        *,
        event_type: str,
        actor: str,
        note: str,
    ) -> None:
        self.save_regression_alert(alert, event_type=event_type, actor=actor, note=note)

    def list_regression_alert_events(self, alert_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT alert_id, event_type, actor, note, created_at
                FROM regression_alert_events
                WHERE alert_id = ?
                ORDER BY id ASC
                """,
                (alert_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_regression_alerts(
        self,
        rollout_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if rollout_id:
                rows = conn.execute(
                    """
                    SELECT alert_json FROM regression_alerts
                    WHERE rollout_id = ?
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (rollout_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT alert_json FROM regression_alerts ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        items = [json.loads(r["alert_json"]) for r in rows]
        if status:
            items = [a for a in items if a.get("status") == status]
        return items

    # ------------------------------------------------------------------
    # Sprint 5: Atomic Job Claim/Complete/Cancel/Retry & Rollout/Approval CAS
    # ------------------------------------------------------------------

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        """Atomically claim the oldest queued job via BEGIN IMMEDIATE CAS."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT job_id, record_json FROM evaluation_jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            rec = json.loads(row["record_json"])
            rec["status"] = "running"
            rec["attempt_count"] = int(rec.get("attempt_count", 0)) + 1
            rec["current_stage"] = "claimed"
            rec["progress_pct"] = 5
            rec["started_at"] = rec.get("started_at") or now_iso
            cur = conn.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'running', record_json = ?
                WHERE job_id = ? AND status = 'queued'
                """,
                (json.dumps(rec), rec["job_id"]),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return None
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    rec["job_id"],
                    "running",
                    "claimed",
                    f"Worker claimed job (attempt {rec['attempt_count']}).",
                    now_iso,
                ),
            )
            conn.commit()
            return rec

    def update_running_job_progress(
        self, job_id: str, progress_pct: int, current_stage: str, detail: str = ""
    ) -> bool:
        """Update progress only if the job is still in 'running' status."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None or row["status"] != "running":
                conn.rollback()
                return False
            rec = json.loads(row["record_json"])
            rec["progress_pct"] = progress_pct
            rec["current_stage"] = current_stage
            cur = conn.execute(
                """
                UPDATE evaluation_jobs
                SET record_json = ?
                WHERE job_id = ? AND status = 'running'
                """,
                (json.dumps(rec), job_id),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    job_id,
                    "running",
                    current_stage,
                    detail or current_stage,
                    now_iso,
                ),
            )
            conn.commit()
            return True

    def complete_job_atomic(
        self,
        job_id: str,
        *,
        new_status: str,
        result_ref: dict[str, Any] | None = None,
        error_detail: str | None = None,
    ) -> bool:
        """Atomically transition a 'running' job to 'succeeded' or 'failed'.

        Returns False if the job was cancelled or otherwise no longer 'running',
        guaranteeing a cancelled job can never be overwritten as succeeded.
        """
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None or row["status"] != "running":
                conn.rollback()
                return False
            rec = json.loads(row["record_json"])
            rec["status"] = new_status
            rec["progress_pct"] = 100 if new_status == "succeeded" else rec.get("progress_pct", 0)
            rec["current_stage"] = new_status
            rec["result_ref"] = result_ref
            rec["error_detail"] = error_detail
            rec["completed_at"] = now_iso
            cur = conn.execute(
                """
                UPDATE evaluation_jobs
                SET status = ?, record_json = ?
                WHERE job_id = ? AND status = 'running'
                """,
                (new_status, json.dumps(rec), job_id),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    job_id,
                    new_status,
                    new_status,
                    error_detail or f"Job {new_status}.",
                    now_iso,
                ),
            )
            conn.commit()
            return True

    def cancel_job_atomic(self, job_id: str, actor: str, reason: str) -> dict[str, Any] | None:
        """Atomically cancel a queued or running job via BEGIN IMMEDIATE CAS."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            if row["status"] not in ("queued", "running"):
                conn.rollback()
                raise ValueError(f"Cannot cancel job in terminal status '{row['status']}'.")
            rec = json.loads(row["record_json"])
            rec["status"] = "cancelled"
            rec["current_stage"] = "cancelled"
            rec["error_detail"] = f"Cancelled by {actor}: {reason}"
            rec["completed_at"] = now_iso
            cur = conn.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'cancelled', record_json = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (json.dumps(rec), job_id),
            )
            if cur.rowcount == 0:
                conn.rollback()
                raise ValueError("Concurrent job status change prevented cancellation.")
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    job_id,
                    "cancelled",
                    "cancelled",
                    f"Cancelled by {actor}: {reason}",
                    now_iso,
                ),
            )
            conn.commit()
            return rec

    def retry_interrupted_job_atomic(self, job_id: str) -> dict[str, Any] | None:
        """Explicitly re-queue an interrupted job via BEGIN IMMEDIATE CAS."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, record_json FROM evaluation_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            if row["status"] != "interrupted":
                conn.rollback()
                raise ValueError(
                    f"Only 'interrupted' jobs can be retried (current status: '{row['status']}')."
                )
            rec = json.loads(row["record_json"])
            rec["status"] = "queued"
            rec["current_stage"] = "queued_for_retry"
            rec["progress_pct"] = 0
            rec["started_at"] = None
            rec["error_detail"] = None
            rec["completed_at"] = None
            cur = conn.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'queued', record_json = ?
                WHERE job_id = ? AND status = 'interrupted'
                """,
                (json.dumps(rec), job_id),
            )
            if cur.rowcount == 0:
                conn.rollback()
                raise ValueError("Concurrent job status change prevented retry.")
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    job_id,
                    "queued",
                    "queued_for_retry",
                    "Explicitly re-queued after interruption.",
                    now_iso,
                ),
            )
            conn.commit()
            return rec

    def create_rollout_atomic(
        self,
        *,
        rollout: dict[str, Any],
        rollout_event: dict[str, Any],
        policy_id: str,
        policy_version: int,
        expected_collection_hash: str,
        policy_new_status: str | None = None,
        policy_audit_events: list[dict[str, Any]] | None = None,
    ) -> None:
        """Atomically verify active approval evidence, insert rollout, and update policy."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            approval_id = rollout.get("approval_id") or ""
            code, detail = self._verify_approval_binding_tx(
                conn,
                required_approval_id=approval_id,
                rollout=rollout,
                expected_collection_hash=expected_collection_hash,
            )
            if code != "ok":
                conn.rollback()
                raise ValueError(f"[{code}] {detail}")

            conn.execute(
                """
                INSERT INTO rollouts (
                    rollout_id, policy_id, policy_version, status, rollout_pct,
                    record_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rollout["rollout_id"],
                    rollout["policy_id"],
                    int(rollout["policy_version"]),
                    rollout["status"],
                    int(rollout["rollout_pct"]),
                    json.dumps(rollout),
                    rollout["created_at"],
                    rollout["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO rollout_events (
                    event_id, rollout_id, event_type, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rollout_event["event_id"],
                    rollout_event["rollout_id"],
                    rollout_event["event_type"],
                    json.dumps(rollout_event),
                    rollout_event["created_at"],
                ),
            )
            if policy_new_status is not None:
                conn.execute(
                    """
                    UPDATE routing_policy_versions
                    SET status = ?
                    WHERE policy_id = ? AND version = ?
                    """,
                    (policy_new_status, policy_id, int(policy_version)),
                )
            for audit_ev in policy_audit_events or []:
                conn.execute(
                    """
                    INSERT INTO policy_audit_events (
                        event_id, policy_id, version, previous_state, new_state,
                        actor, reason, evaluation_id, rollout_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit_ev["event_id"],
                        audit_ev["policy_id"],
                        int(audit_ev["version"]),
                        audit_ev["previous_state"],
                        audit_ev["new_state"],
                        audit_ev["actor"],
                        audit_ev["reason"],
                        audit_ev.get("evaluation_id"),
                        audit_ev.get("rollout_id"),
                        audit_ev["created_at"],
                    ),
                )
            conn.commit()

    def commit_rollout_simulation_atomic(
        self,
        *,
        expected_status: str,
        expected_updated_at: str,
        required_approval_id: str,
        simulation: dict[str, Any],
        updated_rollout: dict[str, Any],
        rollout_event: dict[str, Any],
        telemetry_snapshot: dict[str, Any],
        policy_new_status: str | None = None,
        policy_audit_event: dict[str, Any] | None = None,
        conflict_out: dict[str, str] | None = None,
    ) -> bool:
        """Atomically verify persisted rollout+approval evidence + CAS update + simulation.

        Returns False if the approval is missing/revoked/mismatched or if the rollout
        status/updated_at changed concurrently.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT record_json FROM rollouts WHERE rollout_id = ?",
                (updated_rollout["rollout_id"],),
            ).fetchone()
            if row is None:
                conn.rollback()
                if conflict_out is not None:
                    conflict_out["code"] = "concurrent_state_change"
                    conflict_out["detail"] = "Rollout not found."
                return False
            persisted_rollout = json.loads(row["record_json"])
            code, detail = self._verify_approval_binding_tx(
                conn,
                required_approval_id=required_approval_id,
                rollout=persisted_rollout,
            )
            if code != "ok":
                conn.rollback()
                if conflict_out is not None:
                    conflict_out["code"] = code
                    conflict_out["detail"] = detail
                return False
            cur = conn.execute(
                """
                UPDATE rollouts
                SET status = ?, rollout_pct = ?, record_json = ?, updated_at = ?
                WHERE rollout_id = ? AND status = ? AND updated_at = ?
                """,
                (
                    updated_rollout["status"],
                    int(updated_rollout["rollout_pct"]),
                    json.dumps(updated_rollout),
                    updated_rollout["updated_at"],
                    updated_rollout["rollout_id"],
                    expected_status,
                    expected_updated_at,
                ),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False

            conn.execute(
                """
                INSERT INTO rollout_simulations (
                    simulation_id, rollout_id, overall_gate_status, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    simulation["simulation_id"],
                    simulation["rollout_id"],
                    simulation["overall_gate_status"],
                    json.dumps(simulation),
                    simulation["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO rollout_events (
                    event_id, rollout_id, event_type, event_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rollout_event["event_id"],
                    rollout_event["rollout_id"],
                    rollout_event["event_type"],
                    json.dumps(rollout_event),
                    rollout_event["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO rollout_telemetry_snapshots (
                    snapshot_id, rollout_id, simulation_id, snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    telemetry_snapshot["snapshot_id"],
                    telemetry_snapshot["rollout_id"],
                    telemetry_snapshot["simulation_id"],
                    json.dumps(telemetry_snapshot),
                    telemetry_snapshot["created_at"],
                ),
            )
            if policy_new_status is not None and policy_audit_event is not None:
                conn.execute(
                    """
                    UPDATE routing_policy_versions
                    SET status = ?
                    WHERE policy_id = ? AND version = ?
                    """,
                    (
                        policy_new_status,
                        updated_rollout["policy_id"],
                        int(updated_rollout["policy_version"]),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO policy_audit_events (
                        event_id, policy_id, version, previous_state, new_state,
                        actor, reason, evaluation_id, rollout_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        policy_audit_event["event_id"],
                        policy_audit_event["policy_id"],
                        int(policy_audit_event["version"]),
                        policy_audit_event["previous_state"],
                        policy_audit_event["new_state"],
                        policy_audit_event["actor"],
                        policy_audit_event["reason"],
                        policy_audit_event.get("evaluation_id"),
                        policy_audit_event.get("rollout_id"),
                        policy_audit_event["created_at"],
                    ),
                )
            conn.commit()
            return True

    def revoke_approval_and_pause_rollouts_atomic(
        self,
        *,
        approval_id: str,
        updated_approval: dict[str, Any],
        actor_label: str,
        reason: str,
    ) -> list[str]:
        """Atomically revoke an approval and pause any active associated rollouts."""
        now_iso = updated_approval["updated_at"]
        paused_rollout_ids: list[str] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE policy_approvals
                SET decision = ?, record_json = ?, updated_at = ?
                WHERE approval_id = ?
                """,
                (
                    updated_approval["decision"],
                    json.dumps(updated_approval),
                    now_iso,
                    approval_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO policy_approval_events (
                    approval_id, event_type, actor, reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (approval_id, "approval_revoked", actor_label, reason, now_iso),
            )

            rows = conn.execute("SELECT rollout_id, status, record_json FROM rollouts").fetchall()
            for r in rows:
                rec = json.loads(r["record_json"])
                if rec.get("approval_id") != approval_id:
                    continue
                if rec["status"] in ("shadow_configured", "canary_configured"):
                    prev_status = rec["status"]
                    pause_reason = f"Approval {approval_id} revoked by {actor_label}: {reason}"
                    rec["status"] = "paused"
                    rec["pause_reason"] = pause_reason
                    rec["updated_at"] = now_iso
                    conn.execute(
                        """
                        UPDATE rollouts
                        SET status = 'paused', record_json = ?, updated_at = ?
                        WHERE rollout_id = ?
                        """,
                        (json.dumps(rec), now_iso, rec["rollout_id"]),
                    )
                    rev = {
                        "event_id": f"rev_{uuid.uuid4().hex[:12]}",
                        "rollout_id": rec["rollout_id"],
                        "event_type": "approval_revoked_auto_pause",
                        "previous_status": prev_status,
                        "new_status": "paused",
                        "rollout_pct": int(rec["rollout_pct"]),
                        "actor": actor_label,
                        "reason": pause_reason,
                        "metadata": {"approval_id": approval_id},
                        "created_at": now_iso,
                    }
                    conn.execute(
                        """
                        INSERT INTO rollout_events (
                            event_id, rollout_id, event_type, event_json, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            rev["event_id"],
                            rev["rollout_id"],
                            rev["event_type"],
                            json.dumps(rev),
                            now_iso,
                        ),
                    )
                    pol_row = conn.execute(
                        """
                        SELECT status FROM routing_policy_versions
                        WHERE policy_id = ? AND version = ?
                        """,
                        (rec["policy_id"], int(rec["policy_version"])),
                    ).fetchone()
                    if pol_row and pol_row["status"] in ("shadow_configured", "canary_configured"):
                        conn.execute(
                            """
                            UPDATE routing_policy_versions
                            SET status = 'paused'
                            WHERE policy_id = ? AND version = ?
                            """,
                            (rec["policy_id"], int(rec["policy_version"])),
                        )
                        paud = {
                            "event_id": f"paud_{uuid.uuid4().hex[:12]}",
                            "policy_id": rec["policy_id"],
                            "version": int(rec["policy_version"]),
                            "previous_state": pol_row["status"],
                            "new_state": "paused",
                            "actor": actor_label,
                            "reason": pause_reason,
                            "rollout_id": rec["rollout_id"],
                            "created_at": now_iso,
                        }
                        conn.execute(
                            """
                            INSERT INTO policy_audit_events (
                                event_id, policy_id, version, previous_state, new_state,
                                actor, reason, evaluation_id, rollout_id, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                paud["event_id"],
                                paud["policy_id"],
                                int(paud["version"]),
                                paud["previous_state"],
                                paud["new_state"],
                                paud["actor"],
                                paud["reason"],
                                paud.get("evaluation_id"),
                                paud.get("rollout_id"),
                                now_iso,
                            ),
                        )
                    paused_rollout_ids.append(rec["rollout_id"])
                elif rec["status"] == "paused":
                    # Retain paused state & original pause_reason; append explicit audit event
                    rev = {
                        "event_id": f"rev_{uuid.uuid4().hex[:12]}",
                        "rollout_id": rec["rollout_id"],
                        "event_type": "approval_revoked_while_paused",
                        "previous_status": "paused",
                        "new_status": "paused",
                        "rollout_pct": int(rec["rollout_pct"]),
                        "actor": actor_label,
                        "reason": f"Approval {approval_id} revoked while rollout paused: {reason}",
                        "metadata": {"approval_id": approval_id},
                        "created_at": now_iso,
                    }
                    conn.execute(
                        """
                        INSERT INTO rollout_events (
                            event_id, rollout_id, event_type, event_json, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            rev["event_id"],
                            rev["rollout_id"],
                            rev["event_type"],
                            json.dumps(rev),
                            now_iso,
                        ),
                    )
            conn.commit()
        return paused_rollout_ids

    def save_regression_alert_dedup_atomic(
        self,
        alert: dict[str, Any],
        *,
        event_type: str,
        actor: str,
        note: str,
    ) -> bool:
        """Atomically insert a regression alert only if no unresolved alert exists for dedup_key."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                """
                SELECT alert_id FROM regression_alerts
                WHERE rollout_id = ? AND dedup_key = ? AND status IN ('open', 'acknowledged')
                LIMIT 1
                """,
                (alert["rollout_id"], alert["dedup_key"]),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return False
            conn.execute(
                """
                INSERT INTO regression_alerts (
                    alert_id, rollout_id, dedup_key, status, alert_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert["alert_id"],
                    alert["rollout_id"],
                    alert["dedup_key"],
                    alert["status"],
                    json.dumps(alert),
                    alert["created_at"],
                    alert["updated_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO regression_alert_events (
                    alert_id, event_type, actor, note, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (alert["alert_id"], event_type, actor, note, alert["updated_at"]),
            )
            conn.commit()
            return True

    # ------------------------------------------------------------------
    # Sprint 6: Atomic Idempotent Job Submission & Spend-Cap Plans
    # ------------------------------------------------------------------

    def create_evaluation_job_idempotent(
        self,
        record: dict[str, Any],
        *,
        fingerprint_fn: Any,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically insert a job or return existing job for idempotency_key.

        Returns `(job_record, created_new)`.
        Raises `ValueError` (HTTP 409) if the idempotency_key already exists with
        a different payload fingerprint. Never raises an unhandled IntegrityError.
        """
        idem_key = record.get("idempotency_key")
        new_fp = record.get("payload_fingerprint", "")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if idem_key:
                existing_row = conn.execute(
                    "SELECT record_json FROM evaluation_jobs WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
                if existing_row is not None:
                    existing = json.loads(existing_row["record_json"])
                    existing_fp = existing.get("payload_fingerprint") or fingerprint_fn(
                        existing["job_type"], existing.get("payload", {})
                    )
                    if existing_fp != new_fp:
                        conn.rollback()
                        raise ValueError(
                            f"Idempotency key '{idem_key}' was already used with a "
                            "different request payload."
                        )
                    conn.commit()
                    return existing, False

            conn.execute(
                """
                INSERT INTO evaluation_jobs (
                    job_id, job_type, idempotency_key, status, record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["job_id"],
                    record["job_type"],
                    idem_key,
                    record["status"],
                    json.dumps(record),
                    record["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO evaluation_job_events (
                    event_id, job_id, status, stage, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"jev_{uuid.uuid4().hex[:12]}",
                    record["job_id"],
                    record["status"],
                    record.get("current_stage", "queued"),
                    "Job queued.",
                    record["created_at"],
                ),
            )
            conn.commit()
            return record, True

    def save_spend_cap_plan(
        self,
        plan: dict[str, Any],
        *,
        actor: str = "operator",
    ) -> None:
        """Persist an immutable offline spend-cap preflight plan and audit event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO spend_cap_plans (
                    plan_id, source_evaluation_id, collection_id, status, record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    plan["plan_id"],
                    plan["source_evaluation_id"],
                    plan["collection_id"],
                    plan["status"],
                    json.dumps(plan),
                    plan["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO spend_cap_plan_events (
                    plan_id, event_type, actor, detail, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    plan["plan_id"],
                    "spend_cap_plan_created",
                    actor,
                    f"Status={plan['status']} cap={plan['max_cost_cap_units']} RCU",
                    plan["created_at"],
                ),
            )
            conn.commit()

    def get_spend_cap_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM spend_cap_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
        return json.loads(row["record_json"]) if row is not None else None

    def list_spend_cap_plans(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM spend_cap_plans ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Sprint 7: Offline Spend Scenario Explorer Reports
    # ------------------------------------------------------------------

    def save_spend_scenario_report(
        self,
        report: dict[str, Any],
        *,
        actor: str = "operator",
    ) -> None:
        """Persist an immutable offline spend scenario comparison report + audit event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO spend_scenario_reports (
                    report_id, source_evaluation_id, collection_id, record_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report["report_id"],
                    report["source_evaluation_id"],
                    report["collection_id"],
                    json.dumps(report),
                    report["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO spend_scenario_report_events (
                    report_id, event_type, actor, detail, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report["report_id"],
                    "spend_scenario_report_created",
                    actor,
                    f"cap={report['max_cost_cap_units']} RCU scenarios={len(report['scenarios'])}",
                    report["created_at"],
                ),
            )
            conn.commit()

    def get_spend_scenario_report(self, report_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM spend_scenario_reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        return json.loads(row["record_json"]) if row is not None else None

    def list_spend_scenario_reports(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM spend_scenario_reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Sprint 8: Cross-Evaluation Policy Benchmark Reports
    # ------------------------------------------------------------------

    def save_policy_benchmark_report(
        self,
        report: dict[str, Any],
        *,
        actor: str = "operator",
    ) -> None:
        """Atomically persist an immutable cross-evaluation benchmark report + audit event."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO policy_benchmark_reports (
                    report_id, collection_id, baseline_policy_id, routing_strategy,
                    record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    report["report_id"],
                    report["collection_id"],
                    report["baseline_policy_id"],
                    report["routing_strategy"],
                    json.dumps(report),
                    report["created_at"],
                ),
            )
            conn.execute(
                """
                INSERT INTO policy_benchmark_report_events (
                    report_id, event_type, actor, detail, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report["report_id"],
                    "policy_benchmark_report_created",
                    actor,
                    f"evaluations={len(report['source_evaluation_ids'])} "
                    f"collection={report['collection_id']}",
                    report["created_at"],
                ),
            )
            conn.commit()

    def get_policy_benchmark_report(self, report_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM policy_benchmark_reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        return json.loads(row["record_json"]) if row is not None else None

    def list_policy_benchmark_reports(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM policy_benchmark_reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def list_policy_benchmark_report_events(self, report_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, report_id, event_type, actor, detail, created_at
                FROM policy_benchmark_report_events
                WHERE report_id = ?
                ORDER BY id ASC
                """,
                (report_id,),
            ).fetchall()
        return [dict(r) for r in rows]


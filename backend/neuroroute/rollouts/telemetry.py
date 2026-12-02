"""Historical Telemetry Snapshots & Deterministic Regression Alerts (Sprint 5)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.rollouts.schemas import RolloutRecord, RolloutSimulationResult
from neuroroute.storage.db import RunStore

AlertSeverity = Literal["warning", "critical"]
AlertStatus = Literal["open", "acknowledged", "resolved"]


class AlertTransitionRequest(BaseModel):
    """Operator request to acknowledge or resolve a regression alert."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator", min_length=1, max_length=120)
    note: str = Field(default="", max_length=1000)


class TelemetrySnapshot(BaseModel):
    """Append-only baseline-vs-candidate telemetry snapshot from a rollout simulation."""

    snapshot_id: str
    rollout_id: str
    simulation_id: str
    source_evaluation_id: str
    policy_id: str
    policy_version: int
    policy_hash: str
    baseline_policy_id: str
    baseline_policy_version: int
    baseline_policy_hash: str
    collection_id: str
    collection_hash: str
    rollout_pct: int
    execution_kind: Literal["simulated_mock", "live_provider"] = "simulated_mock"
    overall_gate_status: str
    baseline_cohort_size: int
    candidate_cohort_size: int
    baseline_success_rate: float | None = None
    candidate_success_rate: float | None = None
    baseline_failure_rate: float | None = None
    candidate_failure_rate: float | None = None
    baseline_mean_latency_ms: float | None = None
    candidate_mean_latency_ms: float | None = None
    baseline_mean_cost_units: float | None = None
    candidate_mean_cost_units: float | None = None
    baseline_abstention_rate: float | None = None
    candidate_abstention_rate: float | None = None
    baseline_grader_pass_rate: float | None = None
    candidate_grader_pass_rate: float | None = None
    baseline_escalation_count: int | None = None
    candidate_escalation_count: int | None = None
    metric_deltas: list[dict[str, Any]] = Field(default_factory=list)
    category_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    gate_results: list[dict[str, Any]] = Field(default_factory=list)
    auto_paused: bool = False
    created_at: str


class RegressionAlert(BaseModel):
    """Deterministic rule-based alert triggered by a rollout simulation regression."""

    alert_id: str
    rollout_id: str
    policy_id: str
    policy_version: int
    simulation_id: str
    dedup_key: str
    trigger_metric: str
    observed_value: str
    threshold: str
    severity: AlertSeverity
    status: AlertStatus = "open"
    message: str
    acknowledged_by: str | None = None
    resolved_by: str | None = None
    created_at: str
    updated_at: str


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def build_telemetry_snapshot(
    rollout: RolloutRecord,
    sim: RolloutSimulationResult,
) -> TelemetrySnapshot:
    """Create a rich baseline-vs-candidate append-only telemetry snapshot (no invented values)."""
    bs = sim.baseline_summary
    cs = sim.candidate_summary
    return TelemetrySnapshot(
        snapshot_id=f"tsnap_{uuid.uuid4().hex[:12]}",
        rollout_id=rollout.rollout_id,
        simulation_id=sim.simulation_id,
        source_evaluation_id=rollout.source_evaluation_id,
        policy_id=rollout.policy_id,
        policy_version=rollout.policy_version,
        policy_hash=rollout.policy_hash,
        baseline_policy_id=rollout.fallback_policy_id,
        baseline_policy_version=rollout.fallback_policy_version,
        baseline_policy_hash=rollout.fallback_policy_hash,
        collection_id=sim.collection_id,
        collection_hash=sim.collection_hash,
        rollout_pct=sim.rollout_pct,
        execution_kind=sim.execution_kind,
        overall_gate_status=sim.overall_gate_status,
        baseline_cohort_size=bs.total_workloads,
        candidate_cohort_size=cs.total_workloads,
        baseline_success_rate=_safe_rate(bs.succeeded, bs.total_workloads),
        candidate_success_rate=_safe_rate(cs.succeeded, cs.total_workloads),
        baseline_failure_rate=_safe_rate(bs.failed, bs.total_workloads),
        candidate_failure_rate=_safe_rate(cs.failed, cs.total_workloads),
        baseline_mean_latency_ms=bs.mean_latency_ms,
        candidate_mean_latency_ms=cs.mean_latency_ms,
        baseline_mean_cost_units=bs.mean_relative_cost_units,
        candidate_mean_cost_units=cs.mean_relative_cost_units,
        baseline_abstention_rate=_safe_rate(bs.abstention_count, bs.total_workloads),
        candidate_abstention_rate=_safe_rate(cs.abstention_count, cs.total_workloads),
        baseline_grader_pass_rate=bs.pass_rate,
        candidate_grader_pass_rate=cs.pass_rate,
        baseline_escalation_count=bs.escalation_count if bs.total_workloads > 0 else None,
        candidate_escalation_count=cs.escalation_count if cs.total_workloads > 0 else None,
        metric_deltas=[d.model_dump(mode="json") for d in sim.metric_deltas],
        category_comparisons=[c.model_dump(mode="json") for c in sim.category_comparisons],
        gate_results=[g.model_dump(mode="json") for g in sim.gate_results],
        auto_paused=sim.auto_paused,
        created_at=sim.created_at,
    )


def evaluate_and_record_alerts(
    store: RunStore,
    rollout: RolloutRecord,
    sim: RolloutSimulationResult,
) -> list[RegressionAlert]:
    """Deterministically evaluate regression rules and persist concurrency-safe deduped alerts."""
    now_iso = datetime.now(UTC).isoformat()
    created: list[RegressionAlert] = []

    for g in sim.gate_results:
        if g.status not in ("FAIL", "BLOCKED"):
            continue
        dedup_key = f"{rollout.rollout_id}:gate:{g.gate_name}"
        severity: AlertSeverity = "critical" if g.status == "BLOCKED" else "warning"
        alert = RegressionAlert(
            alert_id=f"alrt_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout.rollout_id,
            policy_id=rollout.policy_id,
            policy_version=rollout.policy_version,
            simulation_id=sim.simulation_id,
            dedup_key=dedup_key,
            trigger_metric=g.gate_name,
            observed_value=g.actual_delta or g.candidate_value,
            threshold=g.threshold,
            severity=severity,
            status="open",
            message=f"Gate '{g.gate_name}' {g.status}: {g.reason}",
            created_at=now_iso,
            updated_at=now_iso,
        )
        inserted = store.save_regression_alert_dedup_atomic(
            alert.model_dump(mode="json"),
            event_type="alert_opened",
            actor="deterministic_rule_engine",
            note=alert.message,
        )
        if inserted:
            created.append(alert)

    for cat in sim.category_comparisons:
        if cat.status != "regressed":
            continue
        dedup_key = f"{rollout.rollout_id}:category:{cat.category}"
        alert = RegressionAlert(
            alert_id=f"alrt_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout.rollout_id,
            policy_id=rollout.policy_id,
            policy_version=rollout.policy_version,
            simulation_id=sim.simulation_id,
            dedup_key=dedup_key,
            trigger_metric=f"category:{cat.category}",
            observed_value=f"failure_rate={cat.candidate_failure_rate:.2%}",
            threshold=f"baseline={cat.baseline_failure_rate:.2%}",
            severity="warning",
            status="open",
            message=f"Category '{cat.category}' regressed relative to baseline.",
            created_at=now_iso,
            updated_at=now_iso,
        )
        inserted = store.save_regression_alert_dedup_atomic(
            alert.model_dump(mode="json"),
            event_type="alert_opened",
            actor="deterministic_rule_engine",
            note=alert.message,
        )
        if inserted:
            created.append(alert)

    return created


def transition_alert_status(
    store: RunStore,
    alert_id: str,
    target_status: Literal["acknowledged", "resolved"],
    *,
    actor: str = "operator",
    note: str = "",
) -> RegressionAlert:
    """Acknowledge or resolve a regression alert with append-only audit event."""
    raw = store.get_regression_alert(alert_id)
    if raw is None:
        raise LookupError(f"Alert '{alert_id}' not found.")
    current = RegressionAlert.model_validate(raw)
    if current.status == "resolved":
        raise ValueError("Alert is already resolved.")
    if target_status == "acknowledged" and current.status == "acknowledged":
        return current
    now_iso = datetime.now(UTC).isoformat()
    ack_by = actor if target_status == "acknowledged" else current.acknowledged_by
    updated = current.model_copy(
        update={
            "status": target_status,
            "updated_at": now_iso,
            "acknowledged_by": ack_by,
            "resolved_by": actor if target_status == "resolved" else current.resolved_by,
        }
    )
    store.update_regression_alert_status(
        updated.model_dump(mode="json"),
        event_type=f"alert_{target_status}",
        actor=actor,
        note=note or f"Alert {target_status} by {actor}",
    )
    return updated

"""Historical Telemetry Snapshots & Deterministic Regression Alerts (Sprint 4)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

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
    """Append-only timestamped telemetry snapshot from a rollout simulation."""

    snapshot_id: str
    rollout_id: str
    simulation_id: str
    policy_id: str
    policy_version: int
    baseline_policy_id: str
    baseline_policy_version: int
    collection_id: str
    collection_hash: str
    rollout_pct: int
    baseline_assigned_count: int
    candidate_assigned_count: int
    candidate_success_rate: float | None = None
    candidate_failure_rate: float | None = None
    candidate_mean_latency_ms: float | None = None
    candidate_median_latency_ms: float | None = None
    candidate_mean_rcu: float | None = None
    candidate_abstention_rate: float | None = None
    candidate_escalations: int = 0
    candidate_fallbacks: int = 0
    candidate_pass_rate: float | None = None
    overall_gate_status: str
    execution_kind: Literal["simulated_mock", "live_provider"] = "simulated_mock"
    created_at: str


class RegressionAlert(BaseModel):
    """Deterministic rule-based regression alert."""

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


class AlertActionRequest(BaseModel):
    """Request to acknowledge or resolve a regression alert."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="local-operator", min_length=1, max_length=80)
    note: str = Field(..., min_length=1, max_length=500)


def build_telemetry_snapshot(
    rollout: RolloutRecord,
    sim: RolloutSimulationResult,
) -> TelemetrySnapshot:
    c = sim.candidate_summary
    succ_rate = round(c.succeeded / c.total_workloads, 4) if c.total_workloads > 0 else None
    fail_rate = round(c.failed / c.total_workloads, 4) if c.total_workloads > 0 else None
    abs_rate = round(c.abstention_count / c.succeeded, 4) if c.succeeded > 0 else None
    return TelemetrySnapshot(
        snapshot_id=f"tsnap_{uuid.uuid4().hex[:12]}",
        rollout_id=rollout.rollout_id,
        simulation_id=sim.simulation_id,
        policy_id=rollout.policy_id,
        policy_version=rollout.policy_version,
        baseline_policy_id=rollout.fallback_policy_id,
        baseline_policy_version=rollout.fallback_policy_version,
        collection_id=sim.collection_id,
        collection_hash=sim.collection_hash,
        rollout_pct=sim.rollout_pct,
        baseline_assigned_count=sim.baseline_assigned_count,
        candidate_assigned_count=sim.candidate_assigned_count,
        candidate_success_rate=succ_rate,
        candidate_failure_rate=fail_rate,
        candidate_mean_latency_ms=c.mean_latency_ms,
        candidate_median_latency_ms=c.median_latency_ms,
        candidate_mean_rcu=c.mean_relative_cost_units,
        candidate_abstention_rate=abs_rate,
        candidate_escalations=c.escalation_count,
        candidate_fallbacks=c.fallback_count,
        candidate_pass_rate=c.pass_rate,
        overall_gate_status=sim.overall_gate_status,
        execution_kind=sim.execution_kind,
        created_at=sim.created_at,
    )


def evaluate_and_record_alerts(
    store: RunStore,
    rollout: RolloutRecord,
    sim: RolloutSimulationResult,
) -> list[RegressionAlert]:
    """Deterministically generate and deduplicate regression alerts from gate/category results."""
    created: list[RegressionAlert] = []
    now_iso = datetime.now(UTC).isoformat()

    for gate in sim.gate_results:
        if gate.status not in ("FAIL", "BLOCKED", "INSUFFICIENT_DATA"):
            continue
        severity: AlertSeverity = "critical" if gate.status in ("FAIL", "BLOCKED") else "warning"
        dedup_key = f"{rollout.rollout_id}:{gate.gate_name}:{gate.status}"
        if store.has_open_alert(dedup_key):
            continue
        alert = RegressionAlert(
            alert_id=f"alrt_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout.rollout_id,
            policy_id=rollout.policy_id,
            policy_version=rollout.policy_version,
            simulation_id=sim.simulation_id,
            dedup_key=dedup_key,
            trigger_metric=gate.gate_name,
            observed_value=gate.actual_delta,
            threshold=gate.threshold,
            severity=severity,
            status="open",
            message=gate.reason,
            created_at=now_iso,
            updated_at=now_iso,
        )
        store.save_regression_alert(
            alert.model_dump(mode="json"),
            event_type="alert_opened",
            actor="deterministic_rule_engine",
            note=gate.reason,
        )
        created.append(alert)

    for cat in sim.category_comparisons:
        if cat.status != "regressed":
            continue
        dedup_key = f"{rollout.rollout_id}:category_regression:{cat.category}"
        if store.has_open_alert(dedup_key):
            continue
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
        store.save_regression_alert(
            alert.model_dump(mode="json"),
            event_type="alert_opened",
            actor="deterministic_rule_engine",
            note=alert.message,
        )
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


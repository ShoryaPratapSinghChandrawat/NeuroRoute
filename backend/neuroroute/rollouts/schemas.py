"""Pydantic schemas for Policy Lifecycle Governance, Controlled Rollouts, and Monitoring."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.schemas import PublicMode
from neuroroute.policies.schemas import (
    CategoryComparison,
    GateOutcomeStatus,
    GateResult,
    MetricDelta,
    PromotionGateConfig,
)
from neuroroute.workloads.schemas import ReplayCandidateSummary

PolicyLifecycleState = Literal[
    "active_baseline",
    "draft",
    "evaluated",
    "approved_for_shadow",
    "shadow_configured",
    "canary_configured",
    "paused",
    "rolled_back",
    "archived",
]

RolloutStagePct = Literal[1, 5, 10, 25, 50, 100]
RolloutMode = Literal["shadow", "canary"]
RolloutStatus = Literal[
    "shadow_configured",
    "canary_configured",
    "paused",
    "rolled_back",
    "completed_simulation",
]

ROLLOUT_STAGES: tuple[int, ...] = (1, 5, 10, 25, 50, 100)


class LifecycleTransitionRequest(BaseModel):
    """Validated request to transition a policy version to a new lifecycle state."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(..., ge=1)
    target_state: PolicyLifecycleState
    actor: str = Field(default="operator", min_length=1, max_length=80)
    reason: str = Field(..., min_length=1, max_length=500)
    evaluation_id: str | None = None
    rollout_id: str | None = None


class LifecycleAuditEvent(BaseModel):
    """Append-only policy lifecycle audit event."""

    event_id: str
    policy_id: str
    version: int
    previous_state: str
    new_state: str
    actor: str
    reason: str
    evaluation_id: str | None = None
    approval_id: str | None = None
    rollout_id: str | None = None
    created_at: str


class RolloutCreateRequest(BaseModel):
    """Create a persistent offline/simulated rollout configuration."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(..., min_length=1)
    policy_version: int = Field(..., ge=1)
    fallback_policy_id: str = Field(default="baseline-active", min_length=1)
    fallback_policy_version: int = Field(default=1, ge=1)
    source_evaluation_id: str = Field(..., min_length=1)
    collection_id: str = Field(..., min_length=1)
    routing_strategy: PublicMode = Field(default="adaptive")
    rollout_mode: RolloutMode = Field(default="shadow")
    rollout_pct: RolloutStagePct = Field(default=5)
    cohort_seed: str = Field(default="default-cohort-v1", min_length=1, max_length=120)
    gate_id: str | None = None
    approval_id: str | None = None  # Validated as mandatory in create_rollout -> HTTP 409 if absent
    actor: str = Field(default="operator", min_length=1, max_length=80)


class RolloutRecord(BaseModel):
    """Persisted controlled rollout configuration (simulated/offline only)."""

    rollout_id: str
    policy_id: str
    policy_version: int
    policy_hash: str
    fallback_policy_id: str
    fallback_policy_version: int
    fallback_policy_hash: str
    source_evaluation_id: str
    approval_id: str
    collection_id: str
    routing_strategy: PublicMode
    rollout_mode: RolloutMode
    rollout_pct: RolloutStagePct
    cohort_seed: str
    assignment_strategy: str = "sha256_monotonic_bucket_100"
    gate_config: PromotionGateConfig
    status: RolloutStatus
    execution_kind: Literal["simulated_mock", "live_provider"] = "simulated_mock"
    production_traffic_enabled: bool = False
    last_gate_status: GateOutcomeStatus | None = None
    last_simulated_at: str | None = None
    pause_reason: str | None = None
    created_at: str
    updated_at: str


class CohortAssignment(BaseModel):
    """Deterministic cohort assignment record for one workload."""

    workload_id: str
    cohort_key: str
    bucket: int = Field(..., ge=0, le=99)
    rollout_pct: int
    assigned_cohort: Literal["baseline", "candidate"]
    assigned_policy_id: str
    assigned_policy_version: int
    explanation: str


class RolloutSimulationResult(BaseModel):
    """Persisted result of a shadow or canary offline rollout simulation."""

    simulation_id: str
    rollout_id: str
    rollout_mode: RolloutMode
    rollout_pct: int
    cohort_seed: str
    execution_kind: Literal["simulated_mock", "live_provider"]
    collection_id: str
    collection_hash: str
    workload_count: int
    baseline_assigned_count: int
    candidate_assigned_count: int
    assignments: list[CohortAssignment]
    baseline_summary: ReplayCandidateSummary
    candidate_summary: ReplayCandidateSummary
    metric_deltas: list[MetricDelta]
    category_comparisons: list[CategoryComparison]
    overall_gate_status: GateOutcomeStatus
    gate_results: list[GateResult]
    auto_paused: bool = False
    auto_pause_reason: str | None = None
    created_at: str


class RolloutAdvanceRequest(BaseModel):
    """Advance rollout to a higher percentage stage (requires passing latest gates)."""

    model_config = ConfigDict(extra="forbid")

    target_pct: RolloutStagePct
    actor: str = Field(default="operator", min_length=1, max_length=80)
    reason: str = Field(default="Advancing simulated rollout stage", min_length=1, max_length=500)


class RolloutPauseRequest(BaseModel):
    """Pause a rollout."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator", min_length=1, max_length=80)
    reason: str = Field(..., min_length=1, max_length=500)


class RolloutResumeRequest(BaseModel):
    """Resume a paused rollout."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator", min_length=1, max_length=80)
    reason: str = Field(..., min_length=1, max_length=500)


class RolloutRollbackRequest(BaseModel):
    """Roll back a rollout to its known-good fallback policy version."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator", min_length=1, max_length=80)
    reason: str = Field(..., min_length=1, max_length=500)
    trigger: str = Field(default="operator_action", min_length=1, max_length=120)


class RolloutEvent(BaseModel):
    """Append-only rollout timeline event."""

    event_id: str
    rollout_id: str
    event_type: str
    previous_status: str | None = None
    new_status: str
    rollout_pct: int
    actor: str
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class RolloutMetricsSnapshot(BaseModel):
    """Monitoring snapshot for a rollout (explicitly distinguishes missing telemetry)."""

    rollout_id: str
    status: RolloutStatus
    rollout_mode: RolloutMode
    rollout_pct: int
    execution_kind: Literal["simulated_mock", "live_provider"]
    production_traffic_enabled: bool = False
    telemetry_available: bool
    health_status: Literal[
        "healthy_simulated",
        "degraded_paused",
        "insufficient_evidence",
        "rolled_back",
        "no_telemetry",
    ]
    baseline_request_count: int | None = None
    candidate_request_count: int | None = None
    baseline_summary: ReplayCandidateSummary | None = None
    candidate_summary: ReplayCandidateSummary | None = None
    metric_deltas: list[MetricDelta] = Field(default_factory=list)
    category_comparisons: list[CategoryComparison] = Field(default_factory=list)
    last_gate_status: GateOutcomeStatus | None = None
    last_simulated_at: str | None = None
    note: str = ""

"""Strict Pydantic schemas for Policy Management, Diffs, Promotion Gates, and Evaluations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neuroroute.core.config import PolicyConfig
from neuroroute.core.schemas import PublicMode
from neuroroute.workloads.schemas import ReplayCandidateSummary, ReplayItemOutcome

PolicyLifecycle = Literal[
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
GateOutcomeStatus = Literal["PASS", "FAIL", "INSUFFICIENT_DATA", "BLOCKED"]
RecommendationAction = Literal[
    "RECOMMEND_CONTROLLED_ROLLOUT",
    "DO_NOT_PROMOTE",
    "COLLECT_MORE_EVIDENCE",
    "EVALUATION_BLOCKED",
]
MetricDirection = Literal["beneficial", "harmful", "neutral", "insufficient_evidence"]


class RiskThresholds(BaseModel):
    """Per-risk-level thresholds (low, medium, high) strictly in [0.0, 1.0]."""

    model_config = ConfigDict(extra="forbid")

    low: float = Field(..., ge=0.0, le=1.0)
    medium: float = Field(..., ge=0.0, le=1.0)
    high: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def monotonic_risk_order(self) -> RiskThresholds:
        if not (self.low <= self.medium <= self.high):
            raise ValueError("Risk thresholds must satisfy low <= medium <= high.")
        return self


class PolicyParameters(BaseModel):
    """Strictly validated routing parameters genuinely supported by NeuroRoute's router."""

    model_config = ConfigDict(extra="forbid")

    tau_route: RiskThresholds = Field(
        default_factory=lambda: RiskThresholds(low=0.70, medium=0.80, high=0.90)
    )
    tau_accept: RiskThresholds = Field(
        default_factory=lambda: RiskThresholds(low=0.70, medium=0.78, high=0.88)
    )
    tau_abstain: float = Field(default=0.50, ge=0.0, le=1.0)
    epsilon: float = Field(default=0.03, ge=0.0, le=0.5)
    tau_kb: float = Field(default=0.55, ge=0.0, le=1.0)
    self_consistency_k: int = Field(default=3, ge=1, le=7)
    max_cost_units: float | None = Field(default=None, gt=0.0, le=1000.0)
    max_latency_ms: float | None = Field(default=None, gt=0.0, le=120000.0)
    max_escalations: int = Field(default=2, ge=0, le=5)

    @classmethod
    def from_policy_config(cls, cfg: PolicyConfig) -> PolicyParameters:
        return cls(
            tau_route=RiskThresholds(
                low=float(cfg.tau_route.get("low", 0.70)),
                medium=float(cfg.tau_route.get("medium", 0.80)),
                high=float(cfg.tau_route.get("high", 0.90)),
            ),
            tau_accept=RiskThresholds(
                low=float(cfg.tau_accept.get("low", 0.70)),
                medium=float(cfg.tau_accept.get("medium", 0.78)),
                high=float(cfg.tau_accept.get("high", 0.88)),
            ),
            tau_abstain=float(cfg.tau_abstain),
            epsilon=float(cfg.epsilon),
            tau_kb=float(cfg.tau_kb),
            self_consistency_k=int(cfg.self_consistency_k),
            max_cost_units=cfg.budget.max_cost_units,
            max_latency_ms=cfg.budget.max_latency_ms,
            max_escalations=int(cfg.budget.max_escalations),
        )


class PolicyVersionRecord(BaseModel):
    """Immutable versioned routing policy snapshot."""

    policy_id: str
    version: int
    parent_version: int | None = None
    name: str
    description: str = ""
    parameters: PolicyParameters
    content_sha256: str
    status: PolicyLifecycle = "draft"
    created_at: str


class PolicySummary(BaseModel):
    """Summary of a routing policy and its latest version."""

    policy_id: str
    name: str
    description: str
    is_baseline: bool = False
    latest_version: int
    latest_status: PolicyLifecycle
    latest_hash: str
    version_count: int
    created_at: str
    updated_at: str


class PolicyDetail(PolicySummary):
    """Full policy record including all versions."""

    versions: list[PolicyVersionRecord]


class PolicyCreateRequest(BaseModel):
    """Create a new custom routing policy with initial version 1."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    parameters: PolicyParameters


class PolicyVersionCreateRequest(BaseModel):
    """Create a new immutable version of an existing policy."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(default="", max_length=500)
    parameters: PolicyParameters


class PolicyCloneRequest(BaseModel):
    """Clone an existing policy (or baseline) into a new draft policy."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    source_version: int | None = None


class PolicyCompareRequest(BaseModel):
    """Compare two policy definitions (policy_id + version)."""

    baseline_policy_id: str
    baseline_version: int
    candidate_policy_id: str
    candidate_version: int


class ParameterDiffItem(BaseModel):
    """Single changed routing parameter between baseline and candidate."""

    parameter: str
    baseline_value: Any
    candidate_value: Any


class PolicyDefinitionDiff(BaseModel):
    """Structured diff between two policy versions."""

    baseline_policy_id: str
    baseline_version: int
    baseline_hash: str
    candidate_policy_id: str
    candidate_version: int
    candidate_hash: str
    changed_count: int
    changes: list[ParameterDiffItem]


class PromotionGateConfig(BaseModel):
    """Configurable promotion gate acceptance criteria with safe defaults."""

    model_config = ConfigDict(extra="forbid")

    gate_id: str = Field(default="default-safe-gates", min_length=1, max_length=64)
    name: str = Field(default="Default Safe Promotion Gates", min_length=1, max_length=120)
    min_evaluated_workloads: int = Field(default=5, ge=1, le=1000)
    max_failure_rate_increase: float = Field(default=0.0, ge=0.0, le=1.0)
    max_latency_increase_pct: float = Field(default=25.0, ge=0.0, le=500.0)
    max_relative_cost_increase_pct: float = Field(default=15.0, ge=0.0, le=500.0)
    max_abstention_rate_increase: float = Field(default=0.20, ge=0.0, le=1.0)
    require_graded_quality_gate: bool = Field(default=False)
    min_graded_workloads: int = Field(default=2, ge=1, le=1000)
    min_grader_pass_rate_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    category_max_failure_increase: dict[str, float] = Field(default_factory=dict)

    @field_validator("category_max_failure_increase")
    @classmethod
    def validate_cat_thresholds(cls, v: dict[str, float]) -> dict[str, float]:
        for k, val in v.items():
            if val < 0.0 or val > 1.0:
                raise ValueError(f"Category threshold for '{k}' must be in [0.0, 1.0].")
        return v


class MetricDelta(BaseModel):
    """Baseline vs candidate comparison for a single metric."""

    metric: str
    unit: str
    baseline_value: float | None = None
    candidate_value: float | None = None
    absolute_diff: float | None = None
    relative_pct_change: float | None = None
    direction: MetricDirection
    sufficient_evidence: bool
    note: str = ""


class CategoryComparison(BaseModel):
    """Per-category comparison between baseline and candidate."""

    category: str
    workload_count: int
    baseline_success_rate: float
    candidate_success_rate: float
    baseline_failure_rate: float
    candidate_failure_rate: float
    baseline_mean_cost: float | None = None
    candidate_mean_cost: float | None = None
    baseline_pass_rate: float | None = None
    candidate_pass_rate: float | None = None
    status: Literal["improved", "regressed", "unchanged", "insufficient_evidence"]


class GateResult(BaseModel):
    """Single promotion gate evaluation result."""

    gate_name: str
    threshold: str
    baseline_value: str
    candidate_value: str
    actual_delta: str
    status: GateOutcomeStatus
    reason: str


class RecommendationReport(BaseModel):
    """Deterministic evidence-backed promotion recommendation report."""

    recommendation: RecommendationAction
    overall_gate_status: GateOutcomeStatus
    execution_kind: Literal["simulated_mock", "live_provider"]
    summary: str
    policy_changes: list[ParameterDiffItem]
    improvements: list[str]
    regressions: list[str]
    benefited_categories: list[str]
    regressed_categories: list[str]
    unknowns_and_caveats: list[str]
    next_action: str


class PolicyEvaluationRequest(BaseModel):
    """Run a side-by-side policy evaluation on a saved workload collection."""

    collection_id: str = Field(..., min_length=1)
    baseline_policy_id: str = Field(default="baseline-active")
    baseline_version: int = Field(default=1, ge=1)
    candidate_policy_id: str = Field(..., min_length=1)
    candidate_version: int = Field(..., ge=1)
    routing_strategy: PublicMode = Field(default="adaptive")
    gate_id: str | None = None
    gate_overrides: PromotionGateConfig | None = None


class PolicyEvaluationSummary(BaseModel):
    """Persisted policy evaluation header for history listing."""

    evaluation_id: str
    collection_id: str
    collection_name: str
    collection_hash: str
    routing_strategy: PublicMode
    baseline_policy_id: str
    baseline_version: int
    baseline_hash: str
    candidate_policy_id: str
    candidate_version: int
    candidate_hash: str
    provider_mode: str
    execution_kind: Literal["simulated_mock", "live_provider"]
    workload_count: int
    overall_gate_status: GateOutcomeStatus
    recommendation: RecommendationAction
    created_at: str


class PolicyEvaluationDetail(PolicyEvaluationSummary):
    """Full persisted policy evaluation including diffs, gates, report, and per-item outcomes."""

    gate_config: PromotionGateConfig
    policy_diff: PolicyDefinitionDiff
    baseline_summary: ReplayCandidateSummary
    candidate_summary: ReplayCandidateSummary
    metric_deltas: list[MetricDelta]
    category_comparisons: list[CategoryComparison]
    gate_results: list[GateResult]
    recommendation_report: RecommendationReport
    baseline_outcomes: list[ReplayItemOutcome]
    candidate_outcomes: list[ReplayItemOutcome]
    reproducibility: dict[str, Any] = Field(default_factory=dict)

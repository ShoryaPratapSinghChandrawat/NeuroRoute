"""Core Pydantic v2 data contracts for NeuroRoute (Section 6, 12AE, 12AB, AX, AY)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ErrorCode(str, Enum):
    """Stable API error codes (Section 6)."""

    MISSING_INPUT = "missing_input"
    UNSUPPORTED_MODALITY = "unsupported_modality"
    OVERSIZE = "oversize"
    IMAGE_TOO_LARGE = "image_too_large"
    AUDIO_TOO_LARGE = "audio_too_large"
    INVALID_MEDIA = "invalid_media"
    EMPTY_QUERY = "empty_query"
    RATE_LIMITED = "rate_limited"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PAID_PROVIDER_BLOCKED = "paid_provider_blocked"
    ARTIFACT_ERROR = "artifact_error"


class NeuroRouteError(Exception):
    """Application exception carrying a stable ErrorCode and HTTP status."""

    def __init__(self, code: ErrorCode, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ArtifactError(NeuroRouteError):
    """Typed error raised when a required artifact is missing or corrupt (AY)."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(ErrorCode.ARTIFACT_ERROR, message, status_code=status_code)


class ArtifactPolicy(str, Enum):
    """Artifact loading policy (12AA)."""

    AUTO = "auto"
    NEVER = "never"
    REQUIRED = "required"


class ArtifactStatus(str, Enum):
    """Active artifact status (Section 6, 12AA, AY)."""

    TRAINED_TRUSTED = "trained_trusted"
    TRAINED_MOCK = "trained_mock"
    TUNED_POLICY = "tuned_policy"
    COLD_START = "cold_start"
    IGNORED_BY_POLICY = "ignored_by_policy"


BillingStatus = Literal["free", "paid", "unknown"]
ExecutionTopology = Literal["single_process", "multi_process_single_host", "multi_host"]
ProviderMode = Literal["live", "mock", "mixed"]
RiskLevel = Literal["low", "medium", "high"]
TierName = Literal["S", "M", "L"]
PublicMode = Literal[
    "adaptive",
    "fixed_small",
    "fixed_medium",
    "fixed_large",
    "fixed_max",
    "static_rules",
]
NodeStatus = Literal["pending", "running", "done", "failed", "skipped"]
DecisionType = Literal["accept", "escalate", "abstain"]
VerificationStatus = Literal[
    "ok",
    "failed",
    "verification_unavailable",
    "skipped",
    "simulated_mock",
]
AbstentionReason = Literal[
    "below_tau_accept_high",
    "verification_unavailable",
    "verification_failed",
    "below_tau_abstain",
    "budget_exhausted",
    "no_gain_stop",
]
OracleOutcome = Literal[
    "correct_answer",
    "incorrect_answer",
    "appropriate_abstention",
    "inappropriate_abstention",
]
OracleProvenance = Literal[
    "deterministic_gold",
    "human_verified",
    "llm_judged",
    "mock",
    "unlabelled",
]
SSEEventType = Literal[
    "plan_created",
    "node_started",
    "node_finished",
    "confidence_checked",
    "escalated",
    "finished",
    "error",
]


class BudgetSpec(BaseModel):
    """Explicit per-request resource budgets (Section 6, 12D)."""

    max_total_nodes: int = Field(default=30, ge=1)
    max_model_calls: int = Field(default=16, ge=1)
    max_tool_calls: int = Field(default=6, ge=0)
    max_escalations: int = Field(default=3, ge=0)
    max_cost_units: float = Field(default=60.0, ge=0.0)
    max_latency_ms: int = Field(default=20000, ge=100)


class QueryRequest(BaseModel):
    """Public query request containing only real user inputs (12B)."""

    query: str
    image_b64: str | None = None
    audio_b64: str | None = None
    mode: PublicMode = "adaptive"
    budget: BudgetSpec | None = None
    session_id: str | None = None


class Features(BaseModel):
    """Deterministic query features (Section 5.1, 6)."""

    n_tokens: int = 0
    n_sentences: int = 0
    has_numbers: bool = False
    math_score: float = Field(default=0.0, ge=0.0, le=1.0)
    code_score: float = Field(default=0.0, ge=0.0, le=1.0)
    multi_step_score: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    domain_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    kb_affinity: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_vision: bool = False
    needs_audio: bool = False


class ComplexityEstimate(BaseModel):
    """Complexity and tier correctness estimate (Section 6, 12S)."""

    complexity: float = Field(default=0.0, ge=0.0, le=1.0)
    risk: RiskLevel = "low"
    predicted_tier: TierName = "S"
    estimated_correctness_score: dict[str, float] = Field(default_factory=dict)
    needs_retrieval: bool = False
    needs_vision: bool = False
    needs_audio: bool = False
    tools: list[str] = Field(default_factory=list)
    artifact_policy: ArtifactPolicy = ArtifactPolicy.AUTO
    artifact_status: ArtifactStatus = ArtifactStatus.COLD_START
    rationale: list[str] = Field(default_factory=list)


class PlanNode(BaseModel):
    """Single node in an ExecutionPlan DAG (Section 6)."""

    id: str
    type: str
    component: str
    params: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class StopPolicy(BaseModel):
    """Escalation termination thresholds (Section 5.5, 6)."""

    epsilon: float = 0.03
    tau_accept: float = 0.70
    tau_abstain: float = 0.50


class ExecutionPlan(BaseModel):
    """DAG execution plan (Section 6)."""

    plan_id: str
    nodes: list[PlanNode] = Field(default_factory=list)
    escalation_ladder: list[str] = Field(default_factory=list)
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    stop_policy: StopPolicy = Field(default_factory=StopPolicy)
    rationale: list[str] = Field(default_factory=list)


class ActualProviderCost(BaseModel):
    """Monetary provider cost in a single currency (Section 6, 12AM)."""

    amount: float = Field(ge=0.0)
    currency: str = "USD"


class NodeResult(BaseModel):
    """Per-node execution telemetry (Section 6, 12G, 12AE)."""

    node_id: str
    type: str
    component: str
    status: NodeStatus = "done"
    output: Any = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_units: float = 0.0
    actual_provider_cost: ActualProviderCost | None = None
    avoided_cost_units: float = 0.0
    cache_hit: bool = False
    original_inference_latency_ms: float = 0.0
    cache_lookup_latency_ms: float = 0.0
    node_wall_clock_ms: float = 0.0
    provider: str | None = None
    resolved_model_id: str | None = None
    resolved_model_family: str | None = None
    billing: BillingStatus = "free"
    attempt_id: str | None = None
    verifies_attempt_id: str | None = None
    error: str | None = None
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ConfidenceReport(BaseModel):
    """Correctness and acceptance report (Section 6, 12S, AX)."""

    estimated_correctness_score: float = Field(ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    weights_used: dict[str, float] = Field(default_factory=dict)
    decision: DecisionType = "accept"
    reason: str = ""
    calibrated: bool = False
    verification_status: VerificationStatus = "skipped"
    generator_resolved_family: str | None = None
    verifier_resolved_family: str | None = None
    evidence_class: str | None = None
    abstention_reason: AbstentionReason | None = None


class EscalationEvent(BaseModel):
    """Record of an escalation transition (Section 6, 12AE)."""

    from_tier: str
    to_tier: str
    reason: str
    estimated_correctness_score_before: float
    added_components: list[str] = Field(default_factory=list)


class ProviderUsage(BaseModel):
    """Per-provider request, token, retry, fallback, and quota accounting (Section 6, 12AL)."""

    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    retries: int = 0
    fallbacks: int = 0
    quota_remaining: dict[str, int | None] = Field(default_factory=dict)


class QueryTotals(BaseModel):
    """Aggregate cost, latency, token, cache, and provider telemetry (Section 6, 12G, 12AE)."""

    relative_cost_units: float = 0.0
    actual_provider_cost: ActualProviderCost | None = None
    avoided_cost_units: float = 0.0
    request_wall_clock_ms: float = 0.0
    attempt_critical_path_latency_ms: list[float] = Field(default_factory=list)
    accumulated_attempt_latency_ms: float = 0.0
    sum_node_wall_clock_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    n_model_calls: int = 0
    cache_hits: int = 0
    provider_usage: dict[str, ProviderUsage] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Full response returned by fixed and adaptive pipelines (Section 6, 12AE)."""

    request_id: str
    mode: str
    answer: str
    abstained: bool = False
    low_confidence: bool = False
    estimated_correctness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_report: ConfidenceReport
    estimate: ComplexityEstimate | None = None
    plan: ExecutionPlan
    trace: list[NodeResult] = Field(default_factory=list)
    estimated_correctness_history: list[float] = Field(default_factory=list)
    escalations: list[EscalationEvent] = Field(default_factory=list)
    artifact_status: ArtifactStatus = ArtifactStatus.COLD_START
    verification_status: VerificationStatus = "skipped"
    evidence_class: str | None = None
    abstention_reason: AbstentionReason | None = None
    totals: QueryTotals = Field(default_factory=QueryTotals)
    provider_mode: ProviderMode = "mock"


def compute_oracle_record_id(
    case_id: str,
    route_variant: str,
    evaluation_config_id: str,
    provider_mode: str,
    dataset_version: str,
) -> str:
    """Compute deterministic sha256 record_id for an OracleRecord (Section 6, 12AB, AW)."""
    payload = "|".join(
        [case_id, route_variant, evaluation_config_id, provider_mode, dataset_version]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class OracleRecord(BaseModel):
    """Single canonical oracle record schema (Section 6, 12P, 12AB, AW)."""

    record_id: str | None = None
    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    split: Literal["train", "val", "test"]
    tier: TierName
    route_variant: str = Field(min_length=1)
    components_used: list[str] = Field(default_factory=list)
    retrieval_used: bool = False
    verification_used: bool = False
    evaluation_config_id: str = Field(min_length=1)
    correct: bool | None = None
    outcome: OracleOutcome
    cost_units: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    provenance: OracleProvenance
    provider_mode: ProviderMode
    model_id: str | None = None
    prompt_version: str | None = None
    dataset_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_semantics(self) -> OracleRecord:
        """Validate outcome/correctness consistency, mock provenance, and record_id."""
        if self.outcome in ("appropriate_abstention", "inappropriate_abstention"):
            if self.correct is not None:
                raise ValueError("correct must be None when outcome is an abstention")
        elif self.outcome == "correct_answer":
            if self.correct is not True:
                raise ValueError("correct must be True when outcome is correct_answer")
        elif self.outcome == "incorrect_answer":
            if self.correct is not False:
                raise ValueError("correct must be False when outcome is incorrect_answer")

        if self.provider_mode == "mock" and self.provenance != "mock":
            raise ValueError("provider_mode=mock requires provenance=mock (12AP)")

        expected_id = compute_oracle_record_id(
            self.case_id,
            self.route_variant,
            self.evaluation_config_id,
            self.provider_mode,
            self.dataset_version,
        )
        if self.record_id is None:
            self.record_id = expected_id
        elif self.record_id != expected_id:
            raise ValueError(f"record_id mismatch: expected {expected_id}, got {self.record_id}")
        return self


class MockScenarioContext(BaseModel):
    """Internal-only context for MockProvider in tests and evaluation (12B)."""

    seed: int = 42
    difficulty: float | None = Field(default=None, ge=0.0, le=1.0)
    gold_answer: str | None = None
    force_fail_tiers: list[str] = Field(default_factory=list)
    force_verifier_score: float | None = Field(default=None, ge=0.0, le=1.0)
    force_verifier_verdict: Literal["supported", "unsupported", "uncertain"] | None = None
    force_verifier_family: str | None = None
    verifier_unavailable: bool = False


SplitName = Literal["train", "val", "test"]
GraderType = Literal["exact", "numeric", "keywords", "regex", "llm_rubric"]


class EvalItem(BaseModel):
    """One evaluation dataset record (Section 8)."""

    id: str
    group_id: str
    category: Literal["A", "B", "C", "D", "E", "F"]
    query: str
    image_path: str | None = None
    audio_path: str | None = None
    gold: Any
    grader: GraderType
    rubric: str | None = None
    risk: RiskLevel
    requires: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    split: SplitName


class GradeResult(BaseModel):
    """Output of grading a model response against an EvalItem."""

    correct: bool | None
    outcome: OracleOutcome
    score: float = Field(ge=0.0, le=1.0)
    provenance: OracleProvenance
    reason: str = ""

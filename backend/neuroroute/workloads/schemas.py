"""Pydantic schemas for Workload Lab collections, validation, and replay runs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from neuroroute.core.schemas import PublicMode

GraderKind = Literal["exact", "numeric", "keywords", "regex"]


class WorkloadMessage(BaseModel):
    """Single message in a sanitized workload conversation."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class WorkloadCriteria(BaseModel):
    """Optional deterministic evaluation criteria backed by neuroroute.eval.graders."""

    grader: GraderKind
    expected: Any
    tolerance: float = Field(default=0.01, ge=0.0)


class WorkloadRecord(BaseModel):
    """Validated sanitized workload item."""

    workload_id: str = Field(..., min_length=1, max_length=128)
    messages: list[WorkloadMessage] = Field(..., min_length=1, max_length=20)
    category: str = Field(default="general", min_length=1, max_length=64)
    expected_answer: str | None = Field(default=None, max_length=4000)
    evaluation_criteria: WorkloadCriteria | None = None
    tags: list[str] = Field(default_factory=list, max_length=20)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None

    def primary_query(self) -> str:
        """Render the workload messages into a single query string for existing pipelines."""
        if len(self.messages) == 1 and self.messages[0].role == "user":
            return self.messages[0].content.strip()
        parts: list[str] = []
        for msg in self.messages[:-1]:
            parts.append(f"[{msg.role}] {msg.content.strip()}")
        last = self.messages[-1]
        if parts:
            parts.append(f"[{last.role}] {last.content.strip()}")
            return "\n".join(parts)
        return last.content.strip()


class WorkloadValidationIssue(BaseModel):
    """Line-level validation error for JSONL import preview."""

    line: int
    workload_id: str | None = None
    code: str
    message: str


class WorkloadImportPreviewRequest(BaseModel):
    """Request to validate and preview JSONL workload records before saving."""

    jsonl_text: str = Field(..., min_length=1)


class WorkloadImportPreviewResponse(BaseModel):
    """Validation and preview result for a JSONL workload import."""

    valid_count: int
    invalid_count: int
    total_lines: int
    can_import: bool
    content_sha256: str | None = None
    privacy_notice: str
    valid_records: list[WorkloadRecord]
    issues: list[WorkloadValidationIssue]


class WorkloadCollectionCreateRequest(BaseModel):
    """Create and persist a named workload collection from validated JSONL."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    jsonl_text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkloadCollectionSummary(BaseModel):
    """Summary metadata for a persisted workload collection."""

    collection_id: str
    name: str
    description: str
    record_count: int
    content_sha256: str
    is_sample: bool = False
    categories: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class WorkloadCollectionDetail(WorkloadCollectionSummary):
    """Full workload collection including records."""

    records: list[WorkloadRecord]


class ReplayRequest(BaseModel):
    """Request to replay a saved workload collection against >=2 distinct candidate strategies."""

    collection_id: str = Field(..., min_length=1)
    candidate_modes: list[PublicMode] = Field(..., min_length=2, max_length=6)

    @field_validator("candidate_modes")
    @classmethod
    def require_two_distinct_modes(cls, value: list[PublicMode]) -> list[PublicMode]:
        distinct = list(dict.fromkeys(value))
        if len(distinct) < 2:
            raise ValueError("At least 2 distinct candidate_modes are required for comparison.")
        return distinct


class ReplayGradeOutcome(BaseModel):
    """Optional deterministic grade result when criteria/expected_answer is provided."""

    grader: GraderKind
    passed: bool
    score: float
    detail: str


class ReplayItemOutcome(BaseModel):
    """Recorded outcome of executing one workload under one candidate strategy."""

    workload_id: str
    category: str
    candidate_mode: PublicMode
    status: Literal["completed", "failed"]
    provider_mode: str
    execution_kind: Literal["simulated_mock", "live_provider"]
    message_count: int = 1
    input_fidelity: Literal["single_turn", "flattened_role_prefixed_multi_turn"] = "single_turn"
    request_id: str | None = None
    answer: str | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    low_confidence: bool = False
    verification_status: str | None = None
    latency_ms: float | None = None
    cache_neutral_latency_ms: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    relative_cost_units: float | None = None
    resolved_tiers: list[str] = Field(default_factory=list)
    resolved_models: list[str] = Field(default_factory=list)
    escalation_count: int = 0
    fallback_occurred: bool = False
    trace_summary: list[dict[str, Any]] = Field(default_factory=list)
    grade: ReplayGradeOutcome | None = None
    error_code: str | None = None
    error_message: str | None = None


class ReplayCandidateSummary(BaseModel):
    """Aggregated comparison metrics for one candidate strategy across a collection."""

    candidate_mode: PublicMode
    execution_kind: Literal["simulated_mock", "live_provider"]
    total_workloads: int
    succeeded: int
    failed: int
    mean_latency_ms: float | None = None
    median_latency_ms: float | None = None
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_relative_cost_units: float | None = None
    mean_relative_cost_units: float | None = None
    abstention_count: int = 0
    escalation_count: int = 0
    fallback_count: int = 0
    graded_count: int = 0
    passed_count: int = 0
    pass_rate: float | None = None
    tier_distribution: dict[str, int] = Field(default_factory=dict)


class ReplayRunSummary(BaseModel):
    """Persisted replay run header for listing historical runs."""

    replay_id: str
    collection_id: str
    collection_name: str
    collection_hash: str
    provider_mode: str
    execution_kind: Literal["simulated_mock", "live_provider"]
    status: Literal["completed", "completed_with_errors", "failed"]
    candidate_modes: list[PublicMode]
    workload_count: int
    created_at: str


class ReplayRunDetail(ReplayRunSummary):
    """Full persisted replay run with candidate aggregates and per-workload outcomes."""

    candidate_summaries: list[ReplayCandidateSummary]
    outcomes: list[ReplayItemOutcome]
    reproducibility: dict[str, Any] = Field(default_factory=dict)

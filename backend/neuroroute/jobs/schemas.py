"""Pydantic schemas for Durable Asynchronous Evaluation Jobs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JobType = Literal["workload_replay", "policy_evaluation", "rollout_simulation"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]


class EvaluationJobSubmitRequest(BaseModel):
    """Submit a durable asynchronous job for replay, policy evaluation, or rollout simulation."""

    model_config = ConfigDict(extra="forbid")

    job_type: JobType
    payload: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, max_length=128)


class JobCancelRequest(BaseModel):
    """Operator request to cancel a queued or running evaluation job."""

    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator", min_length=1, max_length=120)
    reason: str = Field(default="Cancelled by operator", max_length=1000)


class EvaluationJobRecord(BaseModel):
    """Persisted evaluation job state."""

    job_id: str
    job_type: JobType
    idempotency_key: str | None = None
    status: JobStatus
    progress_pct: int = Field(default=0, ge=0, le=100)
    current_stage: str = "queued"
    attempt_count: int = 0
    execution_kind: Literal["simulated_mock", "live_provider"] = "simulated_mock"
    payload: dict[str, Any] = Field(default_factory=dict)
    result_ref_id: str | None = None
    result_ref_type: str | None = None
    error_code: str | None = None
    error_detail: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class EvaluationJobEvent(BaseModel):
    """Append-only job lifecycle event."""

    event_id: str
    job_id: str
    status: JobStatus
    stage: str
    message: str
    created_at: str

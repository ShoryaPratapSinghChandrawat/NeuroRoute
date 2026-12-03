"""Pydantic schemas and strict payload validation for Durable Async Evaluation Jobs."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.policies.schemas import PolicyEvaluationRequest, PromotionGateConfig
from neuroroute.workloads.schemas import ReplayRequest

JobType = Literal["workload_replay", "policy_evaluation", "rollout_simulation"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]


class RolloutSimulationJobPayload(BaseModel):
    """Strict typed payload for rollout_simulation async jobs."""

    model_config = ConfigDict(extra="forbid")

    rollout_id: str = Field(..., min_length=1)
    actor: str = Field(default="async_worker", min_length=1, max_length=120)
    gate_overrides: PromotionGateConfig | None = None


def validate_job_payload(job_type: JobType, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a job payload strictly before queue insertion."""
    if job_type == "workload_replay":
        return ReplayRequest.model_validate(payload).model_dump(mode="json")
    if job_type == "policy_evaluation":
        return PolicyEvaluationRequest.model_validate(payload).model_dump(mode="json")
    if job_type == "rollout_simulation":
        return RolloutSimulationJobPayload.model_validate(payload).model_dump(mode="json")
    raise ValueError(f"Unsupported job_type: {job_type}")


def compute_job_fingerprint(job_type: JobType, normalized_payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint for idempotency-key binding."""
    canonical = json.dumps(
        {"job_type": job_type, "payload": normalized_payload},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    payload_fingerprint: str = ""
    status: JobStatus
    progress_pct: int = Field(default=0, ge=0, le=100)
    current_stage: str = "queued"
    attempt_count: int = 0
    execution_kind: Literal["simulated_mock", "live_provider"] = "simulated_mock"
    payload: dict[str, Any] = Field(default_factory=dict)
    result_ref: dict[str, Any] | None = None
    error_detail: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class EvaluationJobEvent(BaseModel):
    """Append-only job lifecycle audit event."""

    event_id: str
    job_id: str
    event_type: str
    status: JobStatus
    progress_pct: int = 0
    detail: str = ""
    created_at: str

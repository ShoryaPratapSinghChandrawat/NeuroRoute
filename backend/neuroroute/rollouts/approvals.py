"""Operator Approval Workflow tied to immutable evaluation evidence (Sprint 4)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.schemas import PublicMode
from neuroroute.storage.db import RunStore

ApprovalDecision = Literal["pending", "approved", "rejected", "revoked"]
IdentityVerificationMode = Literal["local_operator_self_assertion"]


class PolicyApprovalCreateRequest(BaseModel):
    """Create an explicit approval/rejection record bound to an immutable evaluation."""

    model_config = ConfigDict(extra="forbid")

    source_evaluation_id: str = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    reason: str = Field(..., min_length=1, max_length=500)
    approver_label: str = Field(default="local-operator", min_length=1, max_length=80)


class PolicyApprovalRevokeRequest(BaseModel):
    """Revoke a previously approved policy record."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=1, max_length=500)
    actor_label: str = Field(default="local-operator", min_length=1, max_length=80)


class PolicyApprovalRecord(BaseModel):
    """Persisted operator approval bound to immutable policy, baseline, collection & eval hashes."""

    approval_id: str
    policy_id: str
    policy_version: int
    policy_hash: str
    baseline_policy_id: str
    baseline_version: int
    baseline_hash: str
    source_evaluation_id: str
    collection_id: str
    collection_hash: str
    routing_strategy: PublicMode
    execution_kind: Literal["simulated_mock", "live_provider"]
    gate_status: str
    decision: ApprovalDecision
    reason: str
    approver_label: str
    identity_verification_mode: IdentityVerificationMode = "local_operator_self_assertion"
    identity_disclaimer: str = (
        "Local operator self-assertion only; no independent multi-person authentication enforced."
    )
    created_at: str
    updated_at: str


class PolicyApprovalService:
    """Manages evidence-bound operator approvals and revocations."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    def create_approval(self, req: PolicyApprovalCreateRequest) -> PolicyApprovalRecord:
        ev = self.store.get_policy_evaluation(req.source_evaluation_id)
        if ev is None:
            raise LookupError(f"Source evaluation '{req.source_evaluation_id}' not found.")

        if req.decision == "approved":
            if ev["execution_kind"] != "simulated_mock" or ev["provider_mode"] != "mock":
                raise ValueError(
                    "Sprint 4 approvals require offline mock-provider evaluation evidence."
                )
            if ev["overall_gate_status"] != "PASS":
                raise ValueError(
                    f"Cannot approve evaluation with gate status '{ev['overall_gate_status']}' "
                    "(PASS required)."
                )

        now_iso = datetime.now(UTC).isoformat()
        rec = PolicyApprovalRecord(
            approval_id=f"appr_{uuid.uuid4().hex[:12]}",
            policy_id=ev["candidate_policy_id"],
            policy_version=int(ev["candidate_version"]),
            policy_hash=ev["candidate_hash"],
            baseline_policy_id=ev["baseline_policy_id"],
            baseline_version=int(ev["baseline_version"]),
            baseline_hash=ev["baseline_hash"],
            source_evaluation_id=ev["evaluation_id"],
            collection_id=ev["collection_id"],
            collection_hash=ev["collection_hash"],
            routing_strategy=ev["routing_strategy"],
            execution_kind=ev["execution_kind"],
            gate_status=ev["overall_gate_status"],
            decision=req.decision,
            reason=req.reason.strip(),
            approver_label=req.approver_label.strip(),
            created_at=now_iso,
            updated_at=now_iso,
        )
        self.store.save_policy_approval(
            rec.model_dump(mode="json"),
            event_type=f"approval_{req.decision}",
            actor=rec.approver_label,
            reason=rec.reason,
        )
        return rec

    def revoke_approval(
        self,
        approval_id: str,
        req: PolicyApprovalRevokeRequest,
    ) -> PolicyApprovalRecord:
        raw = self.store.get_policy_approval(approval_id)
        if raw is None:
            raise LookupError(f"Approval '{approval_id}' not found.")
        rec = PolicyApprovalRecord.model_validate(raw)
        if rec.decision == "revoked":
            return rec
        now_iso = datetime.now(UTC).isoformat()
        updated = rec.model_copy(update={"decision": "revoked", "updated_at": now_iso})
        self.store.revoke_approval_and_pause_rollouts_atomic(
            approval_id=approval_id,
            updated_approval=updated.model_dump(mode="json"),
            actor_label=req.actor_label.strip(),
            reason=req.reason.strip(),
        )
        return updated

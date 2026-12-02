"""Offline Spend-Cap Planner (Sprint 6).

Computes reproducible projected cost-unit exposure from pinned offline mock
source-evaluation evidence and persists an immutable preflight plan.

IMPORTANT:
- All values are NeuroRoute simulated relative cost units (RCU), NEVER real
  currency (USD/INR), invoices, or live provider charges.
- A passing spend-cap plan does NOT bypass operator approval requirements or
  enable live/paid provider dispatch (`paid_dispatch_not_supported` remains
  permanently enforced).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.rollouts.schemas import RolloutMode, RolloutStagePct
from neuroroute.storage.db import RunStore

SpendCapPlanStatus = Literal["PASS", "BLOCKED", "INSUFFICIENT_EVIDENCE"]


class SpendCapPlanCreateRequest(BaseModel):
    """Request to compute and persist an offline spend-cap preflight plan."""

    model_config = ConfigDict(extra="forbid")

    source_evaluation_id: str = Field(..., min_length=1)
    collection_id: str = Field(..., min_length=1)
    rollout_mode: RolloutMode = Field(default="shadow")
    rollout_pct: RolloutStagePct = Field(default=5)
    max_cost_cap_units: float = Field(..., gt=0.0)
    actor: str = Field(default="local-operator", min_length=1, max_length=120)


class SpendCapPlanRecord(BaseModel):
    """Immutable persisted offline spend-cap preflight record."""

    plan_id: str
    source_evaluation_id: str
    source_gate_status: str
    collection_id: str
    collection_hash: str
    workload_count: int
    baseline_policy_id: str
    baseline_version: int
    baseline_hash: str
    candidate_policy_id: str
    candidate_version: int
    candidate_hash: str
    rollout_mode: RolloutMode
    rollout_pct: RolloutStagePct
    calculation_version: str = "sprint6_rcu_v1"
    cost_unit_label: str = "simulated_relative_cost_units"
    baseline_unit_cost: float | None = None
    candidate_unit_cost: float | None = None
    projected_baseline_cost_units: float | None = None
    projected_candidate_cost_units: float | None = None
    projected_combined_cost_units: float | None = None
    max_cost_cap_units: float
    headroom_cost_units: float | None = None
    status: SpendCapPlanStatus
    reason: str
    execution_kind: Literal["simulated_mock"] = "simulated_mock"
    created_at: str


class SpendCapPlannerService:
    """Computes and persists immutable offline spend-cap preflight plans."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    def create_plan(self, req: SpendCapPlanCreateRequest) -> SpendCapPlanRecord:
        ev = self.store.get_policy_evaluation(req.source_evaluation_id)
        if ev is None:
            raise LookupError(f"Source evaluation '{req.source_evaluation_id}' not found.")

        col = self.store.get_workload_collection(req.collection_id)
        if col is None:
            raise LookupError(f"Workload collection '{req.collection_id}' not found.")

        # Strict offline/mock and evidence-binding validation
        if ev.get("execution_kind") != "simulated_mock" or ev.get("provider_mode") != "mock":
            raise ValueError(
                "Spend-Cap Planner requires offline mock evaluation evidence "
                "(execution_kind='simulated_mock', provider_mode='mock')."
            )
        if (
            ev.get("collection_id") != req.collection_id
            or ev.get("collection_hash") != col["content_sha256"]
        ):
            raise ValueError(
                "Source evaluation collection ID/hash does not match the selected collection."
            )

        base_ver = self.store.get_policy_version(
            ev["baseline_policy_id"], int(ev["baseline_version"])
        )
        cand_ver = self.store.get_policy_version(
            ev["candidate_policy_id"], int(ev["candidate_version"])
        )
        if (
            base_ver is None
            or cand_ver is None
            or base_ver["content_sha256"] != ev["baseline_hash"]
            or cand_ver["content_sha256"] != ev["candidate_hash"]
        ):
            raise ValueError(
                "Source evaluation policy version/hash does not match stored policy records."
            )

        workload_count = int(col.get("record_count", len(col.get("records", []))))
        base_summary = ev.get("baseline_summary") or {}
        cand_summary = ev.get("candidate_summary") or {}

        base_unit = base_summary.get("mean_relative_cost_units")
        cand_unit = cand_summary.get("mean_relative_cost_units")
        base_total_n = int(base_summary.get("total_workloads", 0))
        cand_total_n = int(cand_summary.get("total_workloads", 0))

        now_iso = datetime.now(UTC).isoformat()
        plan_id = f"scap_{uuid.uuid4().hex[:12]}"

        # Never invent zero for missing cost measurements
        if (
            workload_count <= 0
            or base_unit is None
            or cand_unit is None
            or base_total_n <= 0
            or cand_total_n <= 0
        ):
            missing_parts: list[str] = []
            if workload_count <= 0:
                missing_parts.append("empty workload collection")
            if base_unit is None or base_total_n <= 0:
                missing_parts.append("baseline mean_relative_cost_units")
            if cand_unit is None or cand_total_n <= 0:
                missing_parts.append("candidate mean_relative_cost_units")
            plan = SpendCapPlanRecord(
                plan_id=plan_id,
                source_evaluation_id=req.source_evaluation_id,
                source_gate_status=str(ev.get("overall_gate_status", "UNKNOWN")),
                collection_id=req.collection_id,
                collection_hash=col["content_sha256"],
                workload_count=workload_count,
                baseline_policy_id=ev["baseline_policy_id"],
                baseline_version=int(ev["baseline_version"]),
                baseline_hash=ev["baseline_hash"],
                candidate_policy_id=ev["candidate_policy_id"],
                candidate_version=int(ev["candidate_version"]),
                candidate_hash=ev["candidate_hash"],
                rollout_mode=req.rollout_mode,
                rollout_pct=req.rollout_pct,
                baseline_unit_cost=float(base_unit) if base_unit is not None else None,
                candidate_unit_cost=float(cand_unit) if cand_unit is not None else None,
                max_cost_cap_units=req.max_cost_cap_units,
                status="INSUFFICIENT_EVIDENCE",
                reason=f"Cannot project cost: missing {', '.join(missing_parts)}.",
                created_at=now_iso,
            )
            self.store.save_spend_cap_plan(plan.model_dump(mode="json"), actor=req.actor)
            return plan

        b_unit = float(base_unit)
        c_unit = float(cand_unit)
        if req.rollout_mode == "shadow":
            # Shadow runs BOTH baseline and candidate across the full collection
            proj_base = round(workload_count * b_unit, 6)
            proj_cand = round(workload_count * c_unit, 6)
        else:
            # Canary splits exposure by rollout_pct
            p = req.rollout_pct / 100.0
            proj_cand = round(workload_count * p * c_unit, 6)
            proj_base = round(workload_count * (1.0 - p) * b_unit, 6)

        proj_combined = round(proj_base + proj_cand, 6)
        headroom = round(req.max_cost_cap_units - proj_combined, 6)

        if proj_combined <= req.max_cost_cap_units:
            status: SpendCapPlanStatus = "PASS"
            reason = (
                f"Projected {proj_combined:.4f} RCU is within cap "
                f"{req.max_cost_cap_units:.4f} RCU (headroom +{headroom:.4f} RCU)."
            )
        else:
            status = "BLOCKED"
            reason = (
                f"Projected {proj_combined:.4f} RCU exceeds cap "
                f"{req.max_cost_cap_units:.4f} RCU (overage {abs(headroom):.4f} RCU)."
            )

        plan = SpendCapPlanRecord(
            plan_id=plan_id,
            source_evaluation_id=req.source_evaluation_id,
            source_gate_status=str(ev.get("overall_gate_status", "UNKNOWN")),
            collection_id=req.collection_id,
            collection_hash=col["content_sha256"],
            workload_count=workload_count,
            baseline_policy_id=ev["baseline_policy_id"],
            baseline_version=int(ev["baseline_version"]),
            baseline_hash=ev["baseline_hash"],
            candidate_policy_id=ev["candidate_policy_id"],
            candidate_version=int(ev["candidate_version"]),
            candidate_hash=ev["candidate_hash"],
            rollout_mode=req.rollout_mode,
            rollout_pct=req.rollout_pct,
            baseline_unit_cost=b_unit,
            candidate_unit_cost=c_unit,
            projected_baseline_cost_units=proj_base,
            projected_candidate_cost_units=proj_cand,
            projected_combined_cost_units=proj_combined,
            max_cost_cap_units=req.max_cost_cap_units,
            headroom_cost_units=headroom,
            status=status,
            reason=reason,
            created_at=now_iso,
        )
        self.store.save_spend_cap_plan(plan.model_dump(mode="json"), actor=req.actor)
        return plan

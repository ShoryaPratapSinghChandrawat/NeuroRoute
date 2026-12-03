"""Offline Spend-Cap Planner & Spend Scenario Explorer (Sprints 6–7).

Computes reproducible projected cost-unit exposure from pinned offline mock
source-evaluation evidence using decimal-safe arithmetic rounded consistently
to six decimal places, and persists immutable preflight plans and multi-stage
scenario comparison reports.

IMPORTANT:
- All values are NeuroRoute simulated relative cost units (RCU), NEVER real
  currency (USD/INR), invoices, or live provider charges.
- Percentages represent expected exposure weights (`N*(1-p)*B + N*p*C`), not
  guaranteed deterministic cohort counts.
- A passing cost-cap or scenario preflight is independent of the source
  evaluation gate and NEVER bypasses operator approval requirements or enables
  live/paid provider dispatch (`paid_dispatch_not_supported` remains
  permanently enforced).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.rollouts.schemas import RolloutMode, RolloutStagePct
from neuroroute.storage.db import RunStore

SpendCapPlanStatus = Literal["PASS", "BLOCKED", "INSUFFICIENT_EVIDENCE"]
CANARY_SCENARIO_STAGES: tuple[int, ...] = (1, 5, 10, 25, 50, 100)
_SIX_DP = Decimal("0.000001")


def _d6(val: Decimal) -> float:
    return float(val.quantize(_SIX_DP, rounding=ROUND_HALF_UP))


def _project_exposure(
    *,
    workload_count: int,
    base_unit: float,
    cand_unit: float,
    rollout_mode: RolloutMode,
    candidate_pct: int,
    max_cap: float,
) -> tuple[float, float, float, float, SpendCapPlanStatus, str]:
    n = Decimal(str(workload_count))
    b = Decimal(str(base_unit))
    c = Decimal(str(cand_unit))
    cap = Decimal(str(max_cap))

    if rollout_mode == "shadow":
        raw_base = n * b
        raw_cand = n * c
    else:
        p = Decimal(str(candidate_pct)) / Decimal("100")
        raw_cand = n * p * c
        raw_base = n * (Decimal("1") - p) * b

    proj_base = raw_base.quantize(_SIX_DP, rounding=ROUND_HALF_UP)
    proj_cand = raw_cand.quantize(_SIX_DP, rounding=ROUND_HALF_UP)
    proj_combined = (raw_base + raw_cand).quantize(_SIX_DP, rounding=ROUND_HALF_UP)
    headroom = (cap - proj_combined).quantize(_SIX_DP, rounding=ROUND_HALF_UP)

    if proj_combined <= cap:
        status: SpendCapPlanStatus = "PASS"
        reason = (
            f"Projected {float(proj_combined):.4f} RCU is within cap "
            f"{float(cap):.4f} RCU (headroom +{float(headroom):.4f} RCU)."
        )
    else:
        status = "BLOCKED"
        reason = (
            f"Projected {float(proj_combined):.4f} RCU exceeds cap "
            f"{float(cap):.4f} RCU (overage {abs(float(headroom)):.4f} RCU)."
        )
    return (
        float(proj_base),
        float(proj_cand),
        float(proj_combined),
        float(headroom),
        status,
        reason,
    )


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
    calculation_version: str = "sprint7_rcu_decimal_v1"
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


class SpendScenarioReportCreateRequest(BaseModel):
    """Request to compute and persist an offline Spend Scenario Explorer report."""

    model_config = ConfigDict(extra="forbid")

    source_evaluation_id: str = Field(..., min_length=1)
    collection_id: str = Field(..., min_length=1)
    max_cost_cap_units: float = Field(..., gt=0.0)
    actor: str = Field(default="local-operator", min_length=1, max_length=120)


class SpendScenarioRow(BaseModel):
    """One scenario projection (shadow or a canary percentage stage)."""

    scenario_name: str
    rollout_mode: RolloutMode
    candidate_pct: int
    projected_baseline_cost_units: float | None = None
    projected_candidate_cost_units: float | None = None
    projected_combined_cost_units: float | None = None
    headroom_cost_units: float | None = None
    status: SpendCapPlanStatus
    reason: str


class SpendScenarioReportRecord(BaseModel):
    """Immutable persisted offline Spend Scenario Explorer comparison report."""

    report_id: str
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
    calculation_version: str = "sprint7_rcu_decimal_v1"
    cost_unit_label: str = "simulated_relative_cost_units"
    baseline_unit_cost: float | None = None
    candidate_unit_cost: float | None = None
    max_cost_cap_units: float
    scenarios: list[SpendScenarioRow]
    highest_cost_scenario: str | None = None
    any_scenario_blocked: bool = False
    execution_kind: Literal["simulated_mock"] = "simulated_mock"
    created_at: str


class SpendCapPlannerService:
    """Computes and persists immutable offline spend-cap plans & scenario reports."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    def _validate_pinned_evidence(
        self, *, source_evaluation_id: str, collection_id: str
    ) -> tuple[dict, dict, int]:
        ev = self.store.get_policy_evaluation(source_evaluation_id)
        if ev is None:
            raise LookupError(f"Source evaluation '{source_evaluation_id}' not found.")

        col = self.store.get_workload_collection(collection_id)
        if col is None:
            raise LookupError(f"Workload collection '{collection_id}' not found.")

        if ev.get("execution_kind") != "simulated_mock" or ev.get("provider_mode") != "mock":
            raise ValueError(
                "Spend-Cap Planner requires offline mock evaluation evidence "
                "(execution_kind='simulated_mock', provider_mode='mock')."
            )
        if (
            ev.get("collection_id") != collection_id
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
        base_total_n = int(base_summary.get("total_workloads", 0))
        cand_total_n = int(cand_summary.get("total_workloads", 0))
        if workload_count > 0 and (
            (base_total_n > 0 and base_total_n != workload_count)
            or (cand_total_n > 0 and cand_total_n != workload_count)
        ):
            raise ValueError(
                f"Evaluation summary workload counts (baseline={base_total_n}, "
                f"candidate={cand_total_n}) do not match pinned collection size ({workload_count})."
            )
        return ev, col, workload_count

    def create_plan(self, req: SpendCapPlanCreateRequest) -> SpendCapPlanRecord:
        ev, col, workload_count = self._validate_pinned_evidence(
            source_evaluation_id=req.source_evaluation_id,
            collection_id=req.collection_id,
        )
        base_summary = ev.get("baseline_summary") or {}
        cand_summary = ev.get("candidate_summary") or {}
        base_unit = base_summary.get("mean_relative_cost_units")
        cand_unit = cand_summary.get("mean_relative_cost_units")
        base_total_n = int(base_summary.get("total_workloads", 0))
        cand_total_n = int(cand_summary.get("total_workloads", 0))

        now_iso = datetime.now(UTC).isoformat()
        plan_id = f"scap_{uuid.uuid4().hex[:12]}"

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
        proj_base, proj_cand, proj_combined, headroom, status, reason = _project_exposure(
            workload_count=workload_count,
            base_unit=b_unit,
            cand_unit=c_unit,
            rollout_mode=req.rollout_mode,
            candidate_pct=req.rollout_pct,
            max_cap=req.max_cost_cap_units,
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

    def create_scenario_report(
        self, req: SpendScenarioReportCreateRequest
    ) -> SpendScenarioReportRecord:
        """Compute and persist immutable shadow + 6-stage canary scenario comparison."""
        ev, col, workload_count = self._validate_pinned_evidence(
            source_evaluation_id=req.source_evaluation_id,
            collection_id=req.collection_id,
        )
        base_summary = ev.get("baseline_summary") or {}
        cand_summary = ev.get("candidate_summary") or {}
        base_unit = base_summary.get("mean_relative_cost_units")
        cand_unit = cand_summary.get("mean_relative_cost_units")
        base_total_n = int(base_summary.get("total_workloads", 0))
        cand_total_n = int(cand_summary.get("total_workloads", 0))

        now_iso = datetime.now(UTC).isoformat()
        report_id = f"scnr_{uuid.uuid4().hex[:12]}"

        missing_evidence = (
            workload_count <= 0
            or base_unit is None
            or cand_unit is None
            or base_total_n <= 0
            or cand_total_n <= 0
        )

        scenario_specs: list[tuple[str, RolloutMode, int]] = [("shadow", "shadow", 100)] + [
            (f"canary_{pct}pct", "canary", pct) for pct in CANARY_SCENARIO_STAGES
        ]

        rows: list[SpendScenarioRow] = []
        highest_name: str | None = None
        highest_val: float = -1.0
        any_blocked = False

        if missing_evidence:
            for name, mode, pct in scenario_specs:
                rows.append(
                    SpendScenarioRow(
                        scenario_name=name,
                        rollout_mode=mode,
                        candidate_pct=pct,
                        status="INSUFFICIENT_EVIDENCE",
                        reason="Missing baseline or candidate mean_relative_cost_units.",
                    )
                )
        else:
            b_unit = float(base_unit)
            c_unit = float(cand_unit)
            for name, mode, pct in scenario_specs:
                pb, pc, comb, hr, st, rsn = _project_exposure(
                    workload_count=workload_count,
                    base_unit=b_unit,
                    cand_unit=c_unit,
                    rollout_mode=mode,
                    candidate_pct=pct,
                    max_cap=req.max_cost_cap_units,
                )
                if comb > highest_val:
                    highest_val = comb
                    highest_name = name
                if st == "BLOCKED":
                    any_blocked = True
                rows.append(
                    SpendScenarioRow(
                        scenario_name=name,
                        rollout_mode=mode,
                        candidate_pct=pct,
                        projected_baseline_cost_units=pb,
                        projected_candidate_cost_units=pc,
                        projected_combined_cost_units=comb,
                        headroom_cost_units=hr,
                        status=st,
                        reason=rsn,
                    )
                )

        report = SpendScenarioReportRecord(
            report_id=report_id,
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
            baseline_unit_cost=float(base_unit) if base_unit is not None else None,
            candidate_unit_cost=float(cand_unit) if cand_unit is not None else None,
            max_cost_cap_units=req.max_cost_cap_units,
            scenarios=rows,
            highest_cost_scenario=highest_name,
            any_scenario_blocked=any_blocked,
            created_at=now_iso,
        )
        self.store.save_spend_scenario_report(report.model_dump(mode="json"), actor=req.actor)
        return report

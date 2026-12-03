"""Rollout Governance & Policy Lifecycle Service (Sprint 3)."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.policies.engine import (
    PolicyEvaluationService,
    compute_category_comparisons,
    compute_metric_deltas,
    evaluate_promotion_gates,
)
from neuroroute.policies.schemas import (
    PolicyVersionRecord,
    PromotionGateConfig,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.rollouts.schemas import (
    CohortAssignment,
    LifecycleAuditEvent,
    PolicyLifecycleState,
    RolloutAdvanceRequest,
    RolloutCreateRequest,
    RolloutEvent,
    RolloutMetricsSnapshot,
    RolloutPauseRequest,
    RolloutRecord,
    RolloutResumeRequest,
    RolloutRollbackRequest,
    RolloutSimulationResult,
    RolloutStatus,
)
from neuroroute.rollouts.telemetry import (
    build_telemetry_snapshot,
    evaluate_and_record_alerts,
)
from neuroroute.storage.db import RunStore
from neuroroute.workloads.replay import _execution_kind_for, aggregate_candidate_outcomes
from neuroroute.workloads.schemas import (
    ReplayCandidateSummary,
    ReplayItemOutcome,
    WorkloadCollectionDetail,
)

ALLOWED_POLICY_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"evaluated", "archived"},
    "evaluated": {"approved_for_shadow", "archived"},
    "approved_for_shadow": {"shadow_configured", "archived"},
    "shadow_configured": {"canary_configured", "paused", "rolled_back", "archived"},
    "canary_configured": {"paused", "rolled_back", "archived"},
    "paused": {"shadow_configured", "canary_configured", "rolled_back", "archived"},
    "rolled_back": {"archived"},
    "archived": set(),
    "active_baseline": set(),  # Immutable baseline
}


def assign_cohort(
    *,
    rollout_id: str,
    cohort_seed: str,
    cohort_key: str,
    rollout_pct: int,
    baseline_policy_id: str,
    baseline_version: int,
    candidate_policy_id: str,
    candidate_version: int,
    workload_id: str,
) -> CohortAssignment:
    """Deterministic, monotonic SHA-256 cohort assignment (0..99 bucket < rollout_pct)."""
    if not cohort_key or not cohort_key.strip():
        raise ValueError("cohort_key must be a non-empty string.")
    if rollout_pct < 0 or rollout_pct > 100:
        raise ValueError("rollout_pct must be in [0, 100].")

    digest = hashlib.sha256(f"{rollout_id}:{cohort_seed}:{cohort_key}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    is_cand = bucket < rollout_pct
    if is_cand:
        return CohortAssignment(
            workload_id=workload_id,
            cohort_key=cohort_key,
            bucket=bucket,
            rollout_pct=rollout_pct,
            assigned_cohort="candidate",
            assigned_policy_id=candidate_policy_id,
            assigned_policy_version=candidate_version,
            explanation=f"bucket {bucket} < {rollout_pct}% -> assigned to candidate",
        )
    return CohortAssignment(
        workload_id=workload_id,
        cohort_key=cohort_key,
        bucket=bucket,
        rollout_pct=rollout_pct,
        assigned_cohort="baseline",
        assigned_policy_id=baseline_policy_id,
        assigned_policy_version=baseline_version,
        explanation=f"bucket {bucket} >= {rollout_pct}% -> assigned to baseline",
    )


class RolloutGovernanceService:
    """Enforces policy lifecycle state machine, controlled rollouts, simulations, and rollback."""

    def __init__(
        self,
        config: AppConfig,
        registry: ProviderRegistry,
        retriever: HybridRetriever,
        store: RunStore,
    ) -> None:
        self.config = config
        self.registry = registry
        self.retriever = retriever
        self.store = store
        self.eval_service = PolicyEvaluationService(config, registry, retriever, store)

    def transition_policy_state(
        self,
        *,
        policy_id: str,
        version: int,
        target_state: PolicyLifecycleState,
        actor: str,
        reason: str,
        evaluation_id: str | None = None,
        rollout_id: str | None = None,
    ) -> LifecycleAuditEvent:
        """Validate and atomically execute a policy lifecycle transition with audit event."""
        ver_raw = self.store.get_policy_version(policy_id, version)
        if ver_raw is None:
            raise LookupError(f"Policy {policy_id} v{version} not found.")

        prev_state = str(ver_raw["status"])
        if prev_state == "active_baseline":
            raise PermissionError("Active baseline policy is immutable and cannot transition.")

        allowed = ALLOWED_POLICY_TRANSITIONS.get(prev_state, set())
        if target_state not in allowed:
            raise ValueError(
                f"Invalid lifecycle transition from '{prev_state}' to '{target_state}' "
                f"(allowed: {sorted(allowed)})."
            )

        # Governance rule: approving for shadow requires a PASSing evaluation
        if target_state == "approved_for_shadow":
            if not evaluation_id:
                raise ValueError(
                    "Transition to 'approved_for_shadow' requires a passing evaluation_id."
                )
            ev_raw = self.store.get_policy_evaluation(evaluation_id)
            if ev_raw is None:
                raise LookupError(f"Evaluation '{evaluation_id}' not found.")
            if (
                ev_raw["candidate_policy_id"] != policy_id
                or int(ev_raw["candidate_version"]) != version
            ):
                raise ValueError("Evaluation does not match target policy_id/version.")
            if ev_raw["overall_gate_status"] != "PASS":
                raise ValueError(
                    f"Cannot approve for shadow: evaluation status is "
                    f"'{ev_raw['overall_gate_status']}' (PASS required)."
                )

        now_iso = datetime.now(UTC).isoformat()
        event = LifecycleAuditEvent(
            event_id=f"paud_{uuid.uuid4().hex[:12]}",
            policy_id=policy_id,
            version=version,
            previous_state=prev_state,
            new_state=target_state,
            actor=actor,
            reason=reason,
            evaluation_id=evaluation_id,
            rollout_id=rollout_id,
            created_at=now_iso,
        )
        self.store.transition_policy_version_atomic(
            policy_id=policy_id,
            version=version,
            new_status=target_state,
            audit_event=event.model_dump(mode="json"),
        )
        return event

    def _require_mock_only(self) -> None:
        """Hard server-side offline/mock-only boundary for Sprint 4 rollout governance."""
        if self.config.provider_mode != "mock":
            raise ValueError(
                f"Offline mock-only rollout boundary violated: active provider_mode is "
                f"'{self.config.provider_mode}' (must be 'mock')."
            )

    def create_rollout(
        self,
        req: RolloutCreateRequest,
        default_gate: PromotionGateConfig,
    ) -> RolloutRecord:
        """Create a persisted simulated rollout strictly bound to its source evaluation."""
        self._require_mock_only()

        cand_raw = self.store.get_policy_version(req.policy_id, req.policy_version)
        if cand_raw is None:
            raise LookupError("Candidate policy version not found.")
        if cand_raw["status"] == "active_baseline":
            raise ValueError("Cannot create a rollout for the immutable active baseline.")

        fb_raw = self.store.get_policy_version(req.fallback_policy_id, req.fallback_policy_version)
        if fb_raw is None:
            raise LookupError("Fallback policy version not found.")

        col_raw = self.store.get_workload_collection(req.collection_id)
        if col_raw is None:
            raise LookupError("Workload collection not found.")

        ev_raw = self.store.get_policy_evaluation(req.source_evaluation_id)
        if ev_raw is None:
            raise LookupError("Source policy evaluation not found.")

        # Strict source-evaluation binding (Sprint 4 Section 4)
        if (
            ev_raw["candidate_policy_id"] != req.policy_id
            or int(ev_raw["candidate_version"]) != req.policy_version
            or ev_raw["candidate_hash"] != cand_raw["content_sha256"]
        ):
            raise ValueError("Source evaluation candidate policy ID/version/hash mismatch.")
        if (
            ev_raw["baseline_policy_id"] != req.fallback_policy_id
            or int(ev_raw["baseline_version"]) != req.fallback_policy_version
            or ev_raw["baseline_hash"] != fb_raw["content_sha256"]
        ):
            raise ValueError("Source evaluation baseline/fallback policy ID/version/hash mismatch.")
        if (
            ev_raw["collection_id"] != req.collection_id
            or ev_raw["collection_hash"] != col_raw["content_sha256"]
        ):
            raise ValueError("Source evaluation workload collection ID/hash mismatch.")
        if ev_raw["routing_strategy"] != req.routing_strategy:
            raise ValueError(
                f"Source evaluation routing_strategy ('{ev_raw['routing_strategy']}') "
                f"does not match requested rollout routing_strategy ('{req.routing_strategy}')."
            )
        if ev_raw["execution_kind"] != "simulated_mock" or ev_raw["provider_mode"] != "mock":
            raise ValueError(
                "Source evaluation must be offline mock evidence (execution_kind='simulated_mock')."
            )
        if ev_raw["overall_gate_status"] != "PASS":
            raise ValueError(
                f"Source evaluation must have status PASS (got {ev_raw['overall_gate_status']})."
            )

        # Sprint 5: Mandatory operator approval validation (HTTP 409 if missing/revoked/mismatched)
        if not req.approval_id:
            raise ValueError(
                "Operator approval_id is mandatory for rollout creation. "
                "Create an approval bound to the source evaluation first."
            )
        appr = self.store.get_policy_approval(req.approval_id)
        if appr is None:
            raise ValueError(f"Approval '{req.approval_id}' not found.")
        if appr["decision"] != "approved":
            raise ValueError(
                f"Approval '{req.approval_id}' is not active (decision='{appr['decision']}')."
            )
        if (
            appr["source_evaluation_id"] != req.source_evaluation_id
            or appr["policy_id"] != req.policy_id
            or int(appr["policy_version"]) != req.policy_version
            or appr["policy_hash"] != cand_raw["content_sha256"]
            or appr["baseline_policy_id"] != req.fallback_policy_id
            or int(appr["baseline_version"]) != req.fallback_policy_version
            or appr["baseline_hash"] != fb_raw["content_sha256"]
            or appr["collection_id"] != req.collection_id
            or appr["collection_hash"] != col_raw["content_sha256"]
            or appr["routing_strategy"] != req.routing_strategy
            or appr["execution_kind"] != "simulated_mock"
            or appr["gate_status"] != "PASS"
        ):
            raise ValueError("Approval evidence does not match rollout parameters.")

        if req.gate_id:
            g_raw = self.store.get_promotion_gate(req.gate_id)
            if g_raw is None:
                raise LookupError("Promotion gate config not found.")
            gate_cfg = PromotionGateConfig.model_validate(g_raw)
        else:
            gate_cfg = default_gate

        rollout_id = f"roll_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(UTC).isoformat()
        initial_status: RolloutStatus = (
            "shadow_configured" if req.rollout_mode == "shadow" else "canary_configured"
        )

        # Build atomic policy lifecycle transitions backed by validated approval_id
        cur_status = str(cand_raw["status"])
        policy_audit_events: list[dict[str, Any]] = []
        target_policy_status: str | None = None

        if cur_status == "evaluated":
            policy_audit_events.append(
                LifecycleAuditEvent(
                    event_id=f"paud_{uuid.uuid4().hex[:12]}",
                    policy_id=req.policy_id,
                    version=req.policy_version,
                    previous_state="evaluated",
                    new_state="approved_for_shadow",
                    actor=req.actor,
                    reason=(
                        f"Approved via {req.approval_id} from passing evaluation "
                        f"{req.source_evaluation_id}"
                    ),
                    evaluation_id=req.source_evaluation_id,
                    approval_id=req.approval_id,
                    rollout_id=rollout_id,
                    created_at=now_iso,
                ).model_dump(mode="json")
            )
            cur_status = "approved_for_shadow"
            target_policy_status = "approved_for_shadow"

        if cur_status == "approved_for_shadow":
            policy_audit_events.append(
                LifecycleAuditEvent(
                    event_id=f"paud_{uuid.uuid4().hex[:12]}",
                    policy_id=req.policy_id,
                    version=req.policy_version,
                    previous_state="approved_for_shadow",
                    new_state="shadow_configured",
                    actor=req.actor,
                    reason=(
                        f"Configured simulated rollout {rollout_id} "
                        f"(approval {req.approval_id})"
                    ),
                    evaluation_id=req.source_evaluation_id,
                    approval_id=req.approval_id,
                    rollout_id=rollout_id,
                    created_at=now_iso,
                ).model_dump(mode="json")
            )
            cur_status = "shadow_configured"
            target_policy_status = "shadow_configured"

        if req.rollout_mode == "canary" and cur_status == "shadow_configured":
            policy_audit_events.append(
                LifecycleAuditEvent(
                    event_id=f"paud_{uuid.uuid4().hex[:12]}",
                    policy_id=req.policy_id,
                    version=req.policy_version,
                    previous_state="shadow_configured",
                    new_state="canary_configured",
                    actor=req.actor,
                    reason=(
                        f"Configured simulated canary rollout {rollout_id} at {req.rollout_pct}% "
                        f"(approval {req.approval_id})"
                    ),
                    evaluation_id=req.source_evaluation_id,
                    approval_id=req.approval_id,
                    rollout_id=rollout_id,
                    created_at=now_iso,
                ).model_dump(mode="json")
            )
            target_policy_status = "canary_configured"

        record = RolloutRecord(
            rollout_id=rollout_id,
            policy_id=req.policy_id,
            policy_version=req.policy_version,
            policy_hash=cand_raw["content_sha256"],
            fallback_policy_id=req.fallback_policy_id,
            fallback_policy_version=req.fallback_policy_version,
            fallback_policy_hash=fb_raw["content_sha256"],
            source_evaluation_id=req.source_evaluation_id,
            approval_id=req.approval_id,
            collection_id=req.collection_id,
            routing_strategy=req.routing_strategy,
            rollout_mode=req.rollout_mode,
            rollout_pct=req.rollout_pct,
            cohort_seed=req.cohort_seed,
            gate_config=gate_cfg,
            status=initial_status,
            execution_kind=_execution_kind_for(self.config.provider_mode),
            production_traffic_enabled=False,
            created_at=now_iso,
            updated_at=now_iso,
        )
        init_event = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout_id,
            event_type="rollout_created",
            previous_status=None,
            new_status=initial_status,
            rollout_pct=req.rollout_pct,
            actor=req.actor,
            reason=f"Created simulated {req.rollout_mode} rollout at {req.rollout_pct}%.",
            metadata={
                "source_evaluation_id": req.source_evaluation_id,
                "approval_id": req.approval_id,
            },
            created_at=now_iso,
        )
        self.store.create_rollout_atomic(
            rollout=record.model_dump(mode="json"),
            rollout_event=init_event.model_dump(mode="json"),
            policy_id=req.policy_id,
            policy_version=req.policy_version,
            expected_collection_hash=col_raw["content_sha256"],
            policy_new_status=target_policy_status,
            policy_audit_events=policy_audit_events,
        )
        return record

    def _require_active_approval(self, rollout: RolloutRecord) -> None:
        """Revalidate that the rollout's bound approval is still active (not revoked)."""
        appr = self.store.get_policy_approval(rollout.approval_id)
        if appr is None or appr["decision"] != "approved":
            decision = appr["decision"] if appr else "missing"
            raise ValueError(
                f"Rollout '{rollout.rollout_id}' cannot proceed: bound approval "
                f"'{rollout.approval_id}' is '{decision}' (must be 'approved')."
            )

    async def simulate_rollout(
        self,
        rollout_id: str,
        *,
        actor: str = "operator",
        gate_overrides: PromotionGateConfig | None = None,
    ) -> RolloutSimulationResult:
        """Run a deterministic offline mock-only shadow or canary simulation."""
        self._require_mock_only()

        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)
        if rollout.status == "rolled_back":
            raise ValueError("Cannot simulate a rollout that has already been rolled back.")
        self._require_active_approval(rollout)

        col_raw = self.store.get_workload_collection(rollout.collection_id)
        if col_raw is None:
            raise LookupError("Workload collection not found.")
        collection = WorkloadCollectionDetail.model_validate(col_raw)

        fb_raw = self.store.get_policy_version(
            rollout.fallback_policy_id, rollout.fallback_policy_version
        )
        cand_raw = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
        if fb_raw is None or cand_raw is None:
            raise LookupError("Fallback or candidate policy version missing.")
        baseline_ver = PolicyVersionRecord.model_validate(fb_raw)
        candidate_ver = PolicyVersionRecord.model_validate(cand_raw)

        sim_id = f"sim_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(UTC).isoformat()
        exec_kind = _execution_kind_for(self.config.provider_mode)

        # Compute deterministic cohort assignments for every workload
        assignments: list[CohortAssignment] = [
            assign_cohort(
                rollout_id=rollout.rollout_id,
                cohort_seed=rollout.cohort_seed,
                cohort_key=rec.workload_id,
                rollout_pct=rollout.rollout_pct,
                baseline_policy_id=baseline_ver.policy_id,
                baseline_version=baseline_ver.version,
                candidate_policy_id=candidate_ver.policy_id,
                candidate_version=candidate_ver.version,
                workload_id=rec.workload_id,
            )
            for rec in collection.records
        ]

        base_ns = f"{sim_id}:baseline:{baseline_ver.content_sha256[:8]}"
        cand_ns = f"{sim_id}:candidate:{candidate_ver.content_sha256[:8]}"

        if rollout.rollout_mode == "shadow":
            # Shadow: both baseline and candidate run on identical full collection
            b_summary, b_outcomes = await self.eval_service._run_policy_pass(
                collection, baseline_ver, rollout.routing_strategy, base_ns
            )
            c_summary, c_outcomes = await self.eval_service._run_policy_pass(
                collection, candidate_ver, rollout.routing_strategy, cand_ns
            )
            base_assigned = len(collection.records)
            cand_assigned = len(collection.records)
        else:
            # Canary: split collection by deterministic cohort assignment
            b_records = [
                rec
                for rec, a in zip(collection.records, assignments, strict=True)
                if a.assigned_cohort == "baseline"
            ]
            c_records = [
                rec
                for rec, a in zip(collection.records, assignments, strict=True)
                if a.assigned_cohort == "candidate"
            ]
            base_assigned = len(b_records)
            cand_assigned = len(c_records)

            b_col = collection.model_copy(
                update={"records": b_records, "record_count": len(b_records)}
            )
            c_col = collection.model_copy(
                update={"records": c_records, "record_count": len(c_records)}
            )

            b_outcomes: list[ReplayItemOutcome] = []
            c_outcomes: list[ReplayItemOutcome] = []
            if b_records:
                b_summary, b_outcomes = await self.eval_service._run_policy_pass(
                    b_col, baseline_ver, rollout.routing_strategy, base_ns
                )
            elif rollout.rollout_pct == 100:
                # At 100% candidate assignment, use pinned source evaluation baseline reference
                src_ev = self.store.get_policy_evaluation(rollout.source_evaluation_id)
                if (
                    src_ev is not None
                    and src_ev["collection_hash"] == collection.content_sha256
                    and src_ev["baseline_hash"] == baseline_ver.content_sha256
                    and src_ev["routing_strategy"] == rollout.routing_strategy
                ):
                    b_summary = ReplayCandidateSummary.model_validate(src_ev["baseline_summary"])
                    b_outcomes = [
                        ReplayItemOutcome.model_validate(o) for o in src_ev["baseline_outcomes"]
                    ]
                else:
                    b_summary = aggregate_candidate_outcomes(
                        rollout.routing_strategy, [], exec_kind
                    )
            else:
                b_summary = aggregate_candidate_outcomes(rollout.routing_strategy, [], exec_kind)
            if c_records:
                c_summary, c_outcomes = await self.eval_service._run_policy_pass(
                    c_col, candidate_ver, rollout.routing_strategy, cand_ns
                )
            else:
                c_summary = aggregate_candidate_outcomes(rollout.routing_strategy, [], exec_kind)

        metric_deltas = compute_metric_deltas(b_summary, c_summary)
        category_comparisons = compute_category_comparisons(b_outcomes, c_outcomes)
        active_gate = gate_overrides or rollout.gate_config
        overall_gate_status, gate_results = evaluate_promotion_gates(
            active_gate, b_summary, c_summary, category_comparisons
        )

        auto_paused = False
        auto_pause_reason: str | None = None
        new_status = rollout.status
        if overall_gate_status in ("FAIL", "BLOCKED"):
            auto_paused = True
            failed_names = ", ".join(
                g.gate_name for g in gate_results if g.status in ("FAIL", "BLOCKED")
            )
            auto_pause_reason = (
                f"Auto-paused due to safety gate {overall_gate_status}: {failed_names}."
            )
            new_status = "paused"

        sim_result = RolloutSimulationResult(
            simulation_id=sim_id,
            rollout_id=rollout.rollout_id,
            rollout_mode=rollout.rollout_mode,
            rollout_pct=rollout.rollout_pct,
            cohort_seed=rollout.cohort_seed,
            execution_kind=exec_kind,
            collection_id=collection.collection_id,
            collection_hash=collection.content_sha256,
            workload_count=len(collection.records),
            baseline_assigned_count=base_assigned,
            candidate_assigned_count=cand_assigned,
            assignments=assignments,
            baseline_summary=b_summary,
            candidate_summary=c_summary,
            metric_deltas=metric_deltas,
            category_comparisons=category_comparisons,
            overall_gate_status=overall_gate_status,
            gate_results=gate_results,
            auto_paused=auto_paused,
            auto_pause_reason=auto_pause_reason,
            created_at=now_iso,
        )

        updated_rollout = rollout.model_copy(
            update={
                "status": new_status,
                "last_gate_status": overall_gate_status,
                "last_simulated_at": now_iso,
                "pause_reason": auto_pause_reason if auto_paused else rollout.pause_reason,
                "updated_at": now_iso,
            }
        )
        ev = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout.rollout_id,
            event_type="auto_paused_safety_gate" if auto_paused else "simulation_completed",
            previous_status=rollout.status,
            new_status=new_status,
            rollout_pct=rollout.rollout_pct,
            actor=actor,
            reason=auto_pause_reason
            or f"Completed {rollout.rollout_mode} simulation ({overall_gate_status}).",
            metadata={"simulation_id": sim_id, "gate_status": overall_gate_status},
            created_at=now_iso,
        )
        pol_new_status: str | None = None
        pol_audit: dict[str, Any] | None = None
        if auto_paused:
            cur_pol = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
            if cur_pol and cur_pol["status"] in ("shadow_configured", "canary_configured"):
                pol_new_status = "paused"
                pol_audit = LifecycleAuditEvent(
                    event_id=f"paud_{uuid.uuid4().hex[:12]}",
                    policy_id=rollout.policy_id,
                    version=rollout.policy_version,
                    previous_state=str(cur_pol["status"]),
                    new_state="paused",
                    actor="safety_gate",
                    reason=auto_pause_reason or "Safety gate failed",
                    rollout_id=rollout.rollout_id,
                    created_at=now_iso,
                ).model_dump(mode="json")

        # Re-verify approval is still active right before atomic CAS commit
        self._require_active_approval(rollout)
        snapshot = build_telemetry_snapshot(updated_rollout, sim_result)
        conflict: dict[str, str] = {}
        committed = self.store.commit_rollout_simulation_atomic(
            expected_status=rollout.status,
            expected_updated_at=rollout.updated_at,
            required_approval_id=rollout.approval_id,
            simulation=sim_result.model_dump(mode="json"),
            updated_rollout=updated_rollout.model_dump(mode="json"),
            rollout_event=ev.model_dump(mode="json"),
            telemetry_snapshot=snapshot.model_dump(mode="json"),
            policy_new_status=pol_new_status,
            policy_audit_event=pol_audit,
            conflict_out=conflict,
        )
        if not committed:
            code = conflict.get("code", "concurrent_state_change")
            detail = conflict.get(
                "detail",
                "Concurrent rollout state change detected during simulation; "
                "simulation result discarded without overwriting newer state.",
            )
            raise ValueError(f"[{code}] {detail}")
        evaluate_and_record_alerts(self.store, updated_rollout, sim_result)
        return sim_result

    def advance_rollout(self, rollout_id: str, req: RolloutAdvanceRequest) -> RolloutRecord:
        """Advance rollout percentage only when latest safety gate status is PASS."""
        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)
        if rollout.status in ("paused", "rolled_back"):
            raise ValueError(f"Cannot advance rollout in status '{rollout.status}'.")
        self._require_active_approval(rollout)
        if rollout.last_gate_status != "PASS":
            raise ValueError(
                f"Cannot advance rollout: latest safety gate status is "
                f"'{rollout.last_gate_status}' (PASS required)."
            )
        if req.target_pct <= rollout.rollout_pct:
            raise ValueError(
                f"target_pct ({req.target_pct}%) must be greater than current "
                f"rollout_pct ({rollout.rollout_pct}%)."
            )

        now_iso = datetime.now(UTC).isoformat()
        new_status: RolloutStatus = (
            "completed_simulation" if req.target_pct == 100 else "canary_configured"
        )
        updated = rollout.model_copy(
            update={
                "rollout_mode": "canary",
                "rollout_pct": req.target_pct,
                "status": new_status,
                "updated_at": now_iso,
            }
        )
        ev = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout_id,
            event_type="rollout_advanced",
            previous_status=rollout.status,
            new_status=new_status,
            rollout_pct=req.target_pct,
            actor=req.actor,
            reason=req.reason,
            metadata={"previous_pct": rollout.rollout_pct, "target_pct": req.target_pct},
            created_at=now_iso,
        )
        pol_audit: dict[str, Any] | None = None
        pol_new_status: str | None = None
        cur_pol = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
        if cur_pol and cur_pol["status"] == "shadow_configured":
            pol_new_status = "canary_configured"
            pol_audit = LifecycleAuditEvent(
                event_id=f"paud_{uuid.uuid4().hex[:12]}",
                policy_id=rollout.policy_id,
                version=rollout.policy_version,
                previous_state="shadow_configured",
                new_state="canary_configured",
                actor=req.actor,
                reason=f"Advanced rollout {rollout_id} to {req.target_pct}% canary",
                rollout_id=rollout_id,
                created_at=now_iso,
            ).model_dump(mode="json")

        conflict: dict[str, str] = {}
        ok = self.store.execute_rollout_transition_atomic(
            expected_rollout_status=rollout.status,
            updated_rollout=updated.model_dump(mode="json"),
            rollout_event=ev.model_dump(mode="json"),
            policy_new_status=pol_new_status,
            policy_audit_event=pol_audit,
            required_approval_id=rollout.approval_id,
            conflict_out=conflict,
        )
        if not ok:
            code = conflict.get("code", "concurrent_state_change")
            detail = conflict.get("detail", "Concurrent rollout state or approval change detected.")
            raise ValueError(f"[{code}] {detail}")
        return updated

    def pause_rollout(self, rollout_id: str, req: RolloutPauseRequest) -> RolloutRecord:
        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)
        if rollout.status == "rolled_back":
            raise ValueError("Cannot pause a rolled-back rollout.")
        if rollout.status == "paused":
            return rollout
        now_iso = datetime.now(UTC).isoformat()
        updated = rollout.model_copy(
            update={"status": "paused", "pause_reason": req.reason, "updated_at": now_iso}
        )
        ev = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout_id,
            event_type="rollout_paused",
            previous_status=rollout.status,
            new_status="paused",
            rollout_pct=rollout.rollout_pct,
            actor=req.actor,
            reason=req.reason,
            created_at=now_iso,
        )
        pol_audit: dict[str, Any] | None = None
        pol_new_status: str | None = None
        cur_pol = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
        if cur_pol and cur_pol["status"] in ("shadow_configured", "canary_configured"):
            pol_new_status = "paused"
            pol_audit = LifecycleAuditEvent(
                event_id=f"paud_{uuid.uuid4().hex[:12]}",
                policy_id=rollout.policy_id,
                version=rollout.policy_version,
                previous_state=str(cur_pol["status"]),
                new_state="paused",
                actor=req.actor,
                reason=req.reason,
                rollout_id=rollout_id,
                created_at=now_iso,
            ).model_dump(mode="json")
        ok = self.store.execute_rollout_transition_atomic(
            expected_rollout_status=rollout.status,
            updated_rollout=updated.model_dump(mode="json"),
            rollout_event=ev.model_dump(mode="json"),
            policy_new_status=pol_new_status,
            policy_audit_event=pol_audit,
        )
        if not ok:
            raise ValueError("Concurrent rollout state change detected; pause aborted.")
        return updated

    def resume_rollout(self, rollout_id: str, req: RolloutResumeRequest) -> RolloutRecord:
        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)
        if rollout.status != "paused":
            raise ValueError(f"Only paused rollouts can be resumed (current: {rollout.status}).")
        self._require_active_approval(rollout)
        if rollout.last_gate_status in ("FAIL", "BLOCKED", "INSUFFICIENT_DATA"):
            raise ValueError(
                f"Cannot resume rollout while last safety gate is '{rollout.last_gate_status}'. "
                "Re-simulate or roll back."
            )
        now_iso = datetime.now(UTC).isoformat()
        resumed_status: RolloutStatus = (
            "shadow_configured" if rollout.rollout_mode == "shadow" else "canary_configured"
        )
        updated = rollout.model_copy(
            update={"status": resumed_status, "pause_reason": None, "updated_at": now_iso}
        )
        ev = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout_id,
            event_type="rollout_resumed",
            previous_status="paused",
            new_status=resumed_status,
            rollout_pct=rollout.rollout_pct,
            actor=req.actor,
            reason=req.reason,
            created_at=now_iso,
        )
        pol_audit: dict[str, Any] | None = None
        pol_new_status: str | None = None
        cur_pol = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
        if cur_pol and cur_pol["status"] == "paused":
            pol_new_status = resumed_status
            pol_audit = LifecycleAuditEvent(
                event_id=f"paud_{uuid.uuid4().hex[:12]}",
                policy_id=rollout.policy_id,
                version=rollout.policy_version,
                previous_state="paused",
                new_state=resumed_status,
                actor=req.actor,
                reason=req.reason,
                rollout_id=rollout_id,
                created_at=now_iso,
            ).model_dump(mode="json")
        conflict: dict[str, str] = {}
        ok = self.store.execute_rollout_transition_atomic(
            expected_rollout_status="paused",
            updated_rollout=updated.model_dump(mode="json"),
            rollout_event=ev.model_dump(mode="json"),
            policy_new_status=pol_new_status,
            policy_audit_event=pol_audit,
            required_approval_id=rollout.approval_id,
            conflict_out=conflict,
        )
        if not ok:
            code = conflict.get("code", "concurrent_state_change")
            detail = conflict.get("detail", "Concurrent rollout state or approval revocation.")
            raise ValueError(f"[{code}] {detail}")
        return updated

    def rollback_rollout(self, rollout_id: str, req: RolloutRollbackRequest) -> RolloutRecord:
        """Idempotent rollback to known-good fallback policy version with audit trail."""
        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)

        # Verify fallback target still exists
        fb_raw = self.store.get_policy_version(
            rollout.fallback_policy_id, rollout.fallback_policy_version
        )
        if fb_raw is None:
            raise ValueError("Fallback policy version does not exist; rollback target invalid.")

        # Idempotent: already rolled back -> return cleanly without corrupting history
        if rollout.status == "rolled_back":
            return rollout

        now_iso = datetime.now(UTC).isoformat()
        updated = rollout.model_copy(
            update={
                "status": "rolled_back",
                "pause_reason": req.reason,
                "updated_at": now_iso,
            }
        )
        ev = RolloutEvent(
            event_id=f"rev_{uuid.uuid4().hex[:12]}",
            rollout_id=rollout_id,
            event_type="rollout_rolled_back",
            previous_status=rollout.status,
            new_status="rolled_back",
            rollout_pct=rollout.rollout_pct,
            actor=req.actor,
            reason=req.reason,
            metadata={
                "trigger": req.trigger,
                "fallback_policy_id": rollout.fallback_policy_id,
                "fallback_policy_version": rollout.fallback_policy_version,
            },
            created_at=now_iso,
        )
        pol_audit: dict[str, Any] | None = None
        pol_new_status: str | None = None
        cur_pol = self.store.get_policy_version(rollout.policy_id, rollout.policy_version)
        if cur_pol and cur_pol["status"] in ("shadow_configured", "canary_configured", "paused"):
            pol_new_status = "rolled_back"
            pol_audit = LifecycleAuditEvent(
                event_id=f"paud_{uuid.uuid4().hex[:12]}",
                policy_id=rollout.policy_id,
                version=rollout.policy_version,
                previous_state=str(cur_pol["status"]),
                new_state="rolled_back",
                actor=req.actor,
                reason=(
                    f"Rolled back to {rollout.fallback_policy_id} "
                    f"v{rollout.fallback_policy_version}: {req.reason}"
                ),
                rollout_id=rollout_id,
                created_at=now_iso,
            ).model_dump(mode="json")

        ok = self.store.execute_rollout_transition_atomic(
            expected_rollout_status=rollout.status,
            updated_rollout=updated.model_dump(mode="json"),
            rollout_event=ev.model_dump(mode="json"),
            policy_new_status=pol_new_status,
            policy_audit_event=pol_audit,
        )
        if not ok:
            # Check idempotency if another request already rolled back concurrently
            latest = self.store.get_rollout(rollout_id)
            if latest and latest["status"] == "rolled_back":
                return RolloutRecord.model_validate(latest)
            raise ValueError("Concurrent rollout state change detected; rollback aborted.")
        return updated

    def get_metrics_snapshot(self, rollout_id: str) -> RolloutMetricsSnapshot:
        """Return monitoring metrics, explicitly distinguishing missing telemetry."""
        raw = self.store.get_rollout(rollout_id)
        if raw is None:
            raise LookupError("Rollout not found.")
        rollout = RolloutRecord.model_validate(raw)
        latest_sim_raw = self.store.get_latest_rollout_simulation(rollout_id)
        if latest_sim_raw is None:
            return RolloutMetricsSnapshot(
                rollout_id=rollout.rollout_id,
                status=rollout.status,
                rollout_mode=rollout.rollout_mode,
                rollout_pct=rollout.rollout_pct,
                execution_kind=rollout.execution_kind,
                production_traffic_enabled=False,
                telemetry_available=False,
                health_status="rolled_back" if rollout.status == "rolled_back" else "no_telemetry",
                note="No simulation telemetry recorded yet. Missing telemetry is NOT healthy.",
            )
        sim = RolloutSimulationResult.model_validate(latest_sim_raw)
        health: str
        if rollout.status == "rolled_back":
            health = "rolled_back"
        elif rollout.status == "paused" or sim.overall_gate_status in ("FAIL", "BLOCKED"):
            health = "degraded_paused"
        elif sim.overall_gate_status == "INSUFFICIENT_DATA":
            health = "insufficient_evidence"
        else:
            health = "healthy_simulated"
        return RolloutMetricsSnapshot(
            rollout_id=rollout.rollout_id,
            status=rollout.status,
            rollout_mode=rollout.rollout_mode,
            rollout_pct=rollout.rollout_pct,
            execution_kind=sim.execution_kind,
            production_traffic_enabled=False,
            telemetry_available=True,
            health_status=health,  # type: ignore[arg-type]
            baseline_request_count=sim.baseline_assigned_count,
            candidate_request_count=sim.candidate_assigned_count,
            baseline_summary=sim.baseline_summary,
            candidate_summary=sim.candidate_summary,
            metric_deltas=sim.metric_deltas,
            category_comparisons=sim.category_comparisons,
            last_gate_status=sim.overall_gate_status,
            last_simulated_at=sim.created_at,
            note="Simulated offline telemetry only; does not represent production traffic.",
        )

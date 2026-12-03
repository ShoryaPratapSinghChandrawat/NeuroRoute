"""FastAPI router for Policy Lifecycle Governance, Controlled Rollouts, and Monitoring."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

from neuroroute.api.routes_policies import _ensure_baseline_policy, _ensure_default_gate
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import PublicMode
from neuroroute.policies.applicability import (
    POLICY_APPLICABILITY_MATRIX,
    get_applicability_for_strategy,
)
from neuroroute.policies.schemas import PromotionGateConfig
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.rollouts.approvals import (
    PolicyApprovalCreateRequest,
    PolicyApprovalRecord,
    PolicyApprovalRevokeRequest,
    PolicyApprovalService,
)
from neuroroute.rollouts.schemas import (
    LifecycleAuditEvent,
    LifecycleTransitionRequest,
    RolloutAdvanceRequest,
    RolloutCreateRequest,
    RolloutEvent,
    RolloutMetricsSnapshot,
    RolloutPauseRequest,
    RolloutRecord,
    RolloutResumeRequest,
    RolloutRollbackRequest,
    RolloutSimulationResult,
)
from neuroroute.rollouts.service import ALLOWED_POLICY_TRANSITIONS, RolloutGovernanceService
from neuroroute.rollouts.spend_cap import (
    SpendCapPlanCreateRequest,
    SpendCapPlannerService,
    SpendCapPlanRecord,
    SpendScenarioReportCreateRequest,
    SpendScenarioReportRecord,
)
from neuroroute.rollouts.telemetry import AlertTransitionRequest, transition_alert_status
from neuroroute.storage.db import RunStore


def build_rollouts_router(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    store: RunStore,
) -> APIRouter:
    """Create the Sprint 3 lifecycle & controlled rollout governance router."""
    router = APIRouter(tags=["rollouts"])
    service = RolloutGovernanceService(config, registry, retriever, store)

    # ---- Policy Applicability & Lifecycle ----

    @router.get("/api/policy-applicability")
    async def policy_applicability(strategy: PublicMode | None = None) -> dict[str, Any]:
        if strategy is not None:
            return {
                "strategy": strategy,
                "parameters": get_applicability_for_strategy(strategy),
            }
        return {"matrix": POLICY_APPLICABILITY_MATRIX}

    @router.get("/api/policy-lifecycle")
    async def list_policy_lifecycle(limit: int = 100) -> dict[str, Any]:
        _ensure_baseline_policy(config, store)
        return {
            "allowed_transitions": {k: sorted(v) for k, v in ALLOWED_POLICY_TRANSITIONS.items()},
            "policies": store.list_policies(),
            "recent_audit_events": store.list_policy_audit_events(limit=limit),
        }

    @router.get("/api/policies/{policy_id}/lifecycle")
    async def get_policy_lifecycle(policy_id: str) -> dict[str, Any]:
        _ensure_baseline_policy(config, store)
        policy = store.get_policy(policy_id)
        if policy is None:
            raise HTTPException(status_code=404, detail="Policy not found.")
        return {
            "policy_id": policy_id,
            "is_baseline": policy["is_baseline"],
            "versions": [
                {
                    "version": v["version"],
                    "status": v["status"],
                    "content_sha256": v["content_sha256"],
                    "allowed_next_states": sorted(
                        ALLOWED_POLICY_TRANSITIONS.get(v["status"], set())
                    ),
                }
                for v in policy["versions"]
            ],
            "audit_events": store.list_policy_audit_events(policy_id=policy_id, limit=100),
        }

    @router.post(
        "/api/policies/{policy_id}/transitions",
        response_model=LifecycleAuditEvent,
        status_code=201,
    )
    async def transition_policy(
        policy_id: str,
        req: LifecycleTransitionRequest,
    ) -> LifecycleAuditEvent:
        _ensure_baseline_policy(config, store)
        try:
            return service.transition_policy_state(
                policy_id=policy_id,
                version=req.version,
                target_state=req.target_state,
                actor=req.actor,
                reason=req.reason,
                evaluation_id=req.evaluation_id,
                rollout_id=req.rollout_id,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/policies/{policy_id}/audit-events")
    async def get_policy_audit_events(policy_id: str, limit: int = 100) -> dict[str, Any]:
        return {
            "policy_id": policy_id,
            "audit_events": store.list_policy_audit_events(policy_id=policy_id, limit=limit),
        }

    # ---- Controlled Rollout Management ----

    @router.get("/api/rollouts")
    async def list_rollouts(limit: int = 50) -> dict[str, Any]:
        return {"rollouts": store.list_rollouts(limit=limit)}

    @router.post("/api/rollouts", response_model=RolloutRecord, status_code=201)
    async def create_rollout(req: RolloutCreateRequest) -> RolloutRecord:
        _ensure_baseline_policy(config, store)
        default_gate = _ensure_default_gate(store)
        try:
            return service.create_rollout(req, default_gate)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/rollouts/{rollout_id}", response_model=RolloutRecord)
    async def get_rollout(rollout_id: str) -> RolloutRecord:
        raw = store.get_rollout(rollout_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Rollout not found.")
        return RolloutRecord.model_validate(raw)

    @router.post(
        "/api/rollouts/{rollout_id}/simulate",
        response_model=RolloutSimulationResult,
        status_code=201,
    )
    async def simulate_rollout(
        rollout_id: str,
        body: dict[str, Any] | None = Body(default=None),
    ) -> RolloutSimulationResult:
        overrides: PromotionGateConfig | None = None
        actor = "operator"
        if body:
            if isinstance(body.get("actor"), str) and body["actor"].strip():
                actor = body["actor"].strip()
            raw_gate = body.get("gate_overrides")
            if raw_gate is None and "gate_id" in body:
                raw_gate = body
            if isinstance(raw_gate, dict) and raw_gate:
                overrides = PromotionGateConfig.model_validate(raw_gate)
        try:
            return await service.simulate_rollout(
                rollout_id,
                actor=actor,
                gate_overrides=overrides,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/rollouts/{rollout_id}/advance", response_model=RolloutRecord)
    async def advance_rollout(rollout_id: str, req: RolloutAdvanceRequest) -> RolloutRecord:
        try:
            return service.advance_rollout(rollout_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/rollouts/{rollout_id}/pause", response_model=RolloutRecord)
    async def pause_rollout(rollout_id: str, req: RolloutPauseRequest) -> RolloutRecord:
        try:
            return service.pause_rollout(rollout_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/rollouts/{rollout_id}/resume", response_model=RolloutRecord)
    async def resume_rollout(rollout_id: str, req: RolloutResumeRequest) -> RolloutRecord:
        try:
            return service.resume_rollout(rollout_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/rollouts/{rollout_id}/rollback", response_model=RolloutRecord)
    async def rollback_rollout(rollout_id: str, req: RolloutRollbackRequest) -> RolloutRecord:
        try:
            return service.rollback_rollout(rollout_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/rollouts/{rollout_id}/events")
    async def get_rollout_events(rollout_id: str, limit: int = 100) -> dict[str, Any]:
        if store.get_rollout(rollout_id) is None:
            raise HTTPException(status_code=404, detail="Rollout not found.")
        return {
            "rollout_id": rollout_id,
            "events": [
                RolloutEvent.model_validate(e).model_dump()
                for e in store.list_rollout_events(rollout_id, limit=limit)
            ],
        }

    # ---- Monitoring & Gate Results ----

    @router.get("/api/rollouts/{rollout_id}/metrics", response_model=RolloutMetricsSnapshot)
    async def get_rollout_metrics(rollout_id: str) -> RolloutMetricsSnapshot:
        try:
            return service.get_metrics_snapshot(rollout_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/rollouts/{rollout_id}/gate-results")
    async def get_rollout_gate_results(rollout_id: str, limit: int = 20) -> dict[str, Any]:
        if store.get_rollout(rollout_id) is None:
            raise HTTPException(status_code=404, detail="Rollout not found.")
        sims = store.list_rollout_simulations(rollout_id, limit=limit)
        return {
            "rollout_id": rollout_id,
            "simulations": [
                {
                    "simulation_id": s["simulation_id"],
                    "rollout_mode": s["rollout_mode"],
                    "rollout_pct": s["rollout_pct"],
                    "overall_gate_status": s["overall_gate_status"],
                    "auto_paused": s["auto_paused"],
                    "auto_pause_reason": s["auto_pause_reason"],
                    "gate_results": s["gate_results"],
                    "created_at": s["created_at"],
                }
                for s in sims
            ],
        }

    # ---- Sprint 4: Operator Approvals ----

    approval_service = PolicyApprovalService(store)

    @router.post("/api/approvals", response_model=PolicyApprovalRecord)
    async def create_approval(req: PolicyApprovalCreateRequest) -> PolicyApprovalRecord:
        try:
            return approval_service.create_approval(req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/approvals")
    async def list_approvals(
        policy_id: str | None = None,
        decision: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        rows = approval_service.list_approvals(
            policy_id=policy_id, decision=decision, limit=limit
        )
        return {"approvals": [r.model_dump(mode="json") for r in rows]}

    @router.post("/api/approvals/{approval_id}/revoke", response_model=PolicyApprovalRecord)
    async def revoke_approval(
        approval_id: str, req: PolicyApprovalRevokeRequest
    ) -> PolicyApprovalRecord:
        try:
            return approval_service.revoke_approval(approval_id, req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/approvals/{approval_id}/events")
    async def list_approval_events(approval_id: str) -> dict[str, Any]:
        if store.get_policy_approval(approval_id) is None:
            raise HTTPException(status_code=404, detail="Approval not found.")
        return {
            "approval_id": approval_id,
            "events": store.list_policy_approval_events(approval_id),
        }

    # ---- Sprint 4: Historical Telemetry & Regression Alerts ----

    @router.get("/api/rollouts/{rollout_id}/telemetry")
    async def get_rollout_telemetry(rollout_id: str, limit: int = 50) -> dict[str, Any]:
        if store.get_rollout(rollout_id) is None:
            raise HTTPException(status_code=404, detail="Rollout not found.")
        return {
            "rollout_id": rollout_id,
            "snapshots": store.list_telemetry_snapshots(rollout_id, limit=limit),
        }

    @router.get("/api/alerts")
    async def list_alerts(
        rollout_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        return {
            "alerts": store.list_regression_alerts(
                rollout_id=rollout_id, status=status, limit=limit
            )
        }

    @router.post("/api/alerts/{alert_id}/acknowledge")
    async def acknowledge_alert(
        alert_id: str, req: AlertTransitionRequest | None = None
    ) -> dict[str, Any]:
        body = req or AlertTransitionRequest()
        try:
            alert = transition_alert_status(
                store, alert_id, "acknowledged", actor=body.actor, note=body.note
            )
            return alert.model_dump(mode="json")
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/alerts/{alert_id}/resolve")
    async def resolve_alert(
        alert_id: str, req: AlertTransitionRequest | None = None
    ) -> dict[str, Any]:
        body = req or AlertTransitionRequest()
        try:
            alert = transition_alert_status(
                store, alert_id, "resolved", actor=body.actor, note=body.note
            )
            return alert.model_dump(mode="json")
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/alerts/{alert_id}/events")
    async def list_alert_events(alert_id: str) -> dict[str, Any]:
        if store.get_regression_alert(alert_id) is None:
            raise HTTPException(status_code=404, detail="Alert not found.")
        return {
            "alert_id": alert_id,
            "events": store.list_regression_alert_events(alert_id),
        }

    # ---- Sprint 6: Offline Spend-Cap Planner ----

    spend_cap_service = SpendCapPlannerService(store)

    @router.post("/api/spend-cap-plans", response_model=SpendCapPlanRecord, status_code=201)
    async def create_spend_cap_plan(req: SpendCapPlanCreateRequest) -> SpendCapPlanRecord:
        try:
            return spend_cap_service.create_plan(req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/spend-cap-plans")
    async def list_spend_cap_plans(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"plans": store.list_spend_cap_plans(limit=limit)}

    @router.get("/api/spend-cap-plans/{plan_id}", response_model=SpendCapPlanRecord)
    async def get_spend_cap_plan(plan_id: str) -> SpendCapPlanRecord:
        raw = store.get_spend_cap_plan(plan_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Spend-cap plan not found.")
        return SpendCapPlanRecord.model_validate(raw)

    # ---- Sprint 7: Offline Spend Scenario Explorer ----

    @router.post(
        "/api/spend-scenario-reports",
        response_model=SpendScenarioReportRecord,
        status_code=201,
    )
    async def create_spend_scenario_report(
        req: SpendScenarioReportCreateRequest,
    ) -> SpendScenarioReportRecord:
        try:
            return spend_cap_service.create_scenario_report(req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/spend-scenario-reports")
    async def list_spend_scenario_reports(
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        return {"reports": store.list_spend_scenario_reports(limit=limit)}

    @router.get(
        "/api/spend-scenario-reports/{report_id}",
        response_model=SpendScenarioReportRecord,
    )
    async def get_spend_scenario_report(report_id: str) -> SpendScenarioReportRecord:
        raw = store.get_spend_scenario_report(report_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Spend scenario report not found.")
        return SpendScenarioReportRecord.model_validate(raw)

    return router

"""Adaptive inference pipeline orchestrator (Section 5, Phase 2 Task 8, 12AA, AY)."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from neuroroute.baselines.fixed import _infer_provider_mode, check_modality_inputs
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ArtifactPolicy,
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    QueryRequest,
    QueryResponse,
)
from neuroroute.executor.escalation import run_with_escalation
from neuroroute.executor.executor import _emit
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.complexity import estimate, resolve_effective_config
from neuroroute.router.planner import plan as build_plan
from neuroroute.storage.db import RunStore


async def run_adaptive(
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    internal_mode: str = "adaptive",
    artifact_policy: ArtifactPolicy | None = None,
    store: RunStore | None = None,
    cache_namespace: str | None = None,
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
    disable_escalation: bool = False,
) -> QueryResponse:
    """Execute the full adaptive pipeline: estimate -> plan -> execute -> confidence -> escalate."""
    if not req.query or not req.query.strip():
        raise NeuroRouteError(ErrorCode.EMPTY_QUERY, "Query cannot be empty.", status_code=400)

    eff_cfg = resolve_effective_config(
        config,
        mode=internal_mode,
        artifact_policy=artifact_policy,
    )
    check_modality_inputs(req, eff_cfg)

    request_id = f"req_{uuid.uuid4().hex[:12]}"
    ns = cache_namespace or internal_mode
    cost_meter = CostMeter(eff_cfg.policy.fixed_costs)
    t_start = time.perf_counter()

    kb_aff = retriever.kb_affinity(req.query)
    est, _feats = estimate(
        req.query,
        has_image=req.image_b64 is not None,
        has_audio=req.audio_b64 is not None,
        kb_affinity=kb_aff,
        config=eff_cfg,
        artifact_policy=eff_cfg.artifact_policy,
    )
    exec_plan = build_plan(est, req, eff_cfg)

    outcome = await run_with_escalation(
        exec_plan,
        est,
        req,
        eff_cfg,
        registry,
        retriever,
        cost_meter,
        cache_namespace=ns,
        strict_live=strict_live,
        allow_mock_fallback=allow_mock_fallback,
        scenario_context=scenario_context,
        event_queue=event_queue,
        disable_escalation=disable_escalation,
    )

    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    totals = cost_meter.summarize(
        outcome.trace,
        request_wall_clock_ms=wall_ms,
        attempt_dags=outcome.attempt_dags,
    )

    resp = QueryResponse(
        request_id=request_id,
        mode=internal_mode,
        answer=outcome.answer,
        abstained=outcome.abstained,
        low_confidence=outcome.low_confidence,
        estimated_correctness_score=outcome.confidence_report.estimated_correctness_score,
        confidence_report=outcome.confidence_report,
        estimate=est,
        plan=exec_plan,
        trace=outcome.trace,
        estimated_correctness_history=outcome.score_history,
        escalations=outcome.escalations,
        artifact_status=eff_cfg.artifact_status,
        verification_status=outcome.confidence_report.verification_status,
        evidence_class=outcome.confidence_report.evidence_class,
        abstention_reason=outcome.confidence_report.abstention_reason,
        totals=totals,
        provider_mode=_infer_provider_mode(outcome.trace),
    )

    if store is not None:
        store.save_run(req.query, resp)

    await _emit(
        event_queue,
        "finished",
        {
            "request_id": resp.request_id,
            "mode": resp.mode,
            "provider_mode": resp.provider_mode,
            "answer": resp.answer,
            "abstained": resp.abstained,
            "abstention_reason": resp.abstention_reason,
            "low_confidence": resp.low_confidence,
            "estimated_correctness_score": resp.estimated_correctness_score,
            "confidence_report": resp.confidence_report.model_dump(),
            "estimate": resp.estimate.model_dump() if resp.estimate else None,
            "artifact_status": resp.artifact_status.value,
            "verification_status": resp.verification_status,
            "evidence_class": resp.evidence_class,
            "escalations": [e.model_dump() for e in resp.escalations],
            "trace": [n.model_dump() for n in resp.trace],
            "totals": resp.totals.model_dump(),
        },
    )
    return resp

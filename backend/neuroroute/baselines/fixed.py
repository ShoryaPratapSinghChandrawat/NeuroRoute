"""Fixed baseline pipelines: fixed_small, fixed_medium, fixed_large, fixed_max (Phase 1 Task 8)."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any

from neuroroute.components.generate import run_generate
from neuroroute.components.retriever import HybridRetriever, is_restricted_domain_query
from neuroroute.components.verifier import run_verify
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ConfidenceReport,
    ErrorCode,
    ExecutionPlan,
    MockScenarioContext,
    NeuroRouteError,
    NodeResult,
    PlanNode,
    ProviderMode,
    QueryRequest,
    QueryResponse,
    StopPolicy,
    VerificationStatus,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore

_IMAGE_REF_RE = re.compile(
    r"\b(this image|attached image|the image|attached chart|this chart|this photo"
    r"|attached photo|this picture|screenshot|in the image)\b",
    re.IGNORECASE,
)


async def emit_response_sse(
    event_queue: asyncio.Queue[dict[str, Any]] | None,
    resp: QueryResponse,
) -> None:
    """Emit SSE events for a non-adaptive pipeline (plan_created -> nodes -> finished)."""
    if event_queue is None:
        return
    await event_queue.put(
        {
            "event": "plan_created",
            "data": {
                "plan_id": resp.plan.plan_id,
                "nodes": [n.model_dump() for n in resp.plan.nodes],
                "escalation_ladder": resp.plan.escalation_ladder,
            },
        }
    )
    for node in resp.trace:
        await event_queue.put(
            {
                "event": "node_started",
                "data": {"node_id": node.node_id, "type": node.type, "component": node.component},
            }
        )
        await event_queue.put(
            {
                "event": "node_finished",
                "data": {
                    "node_id": node.node_id,
                    "type": node.type,
                    "component": node.component,
                    "status": node.status,
                    "cost_units": node.cost_units,
                    "latency_ms": node.original_inference_latency_ms,
                    "original_inference_latency_ms": node.original_inference_latency_ms,
                    "node_wall_clock_ms": node.node_wall_clock_ms,
                    "provider": node.provider,
                    "resolved_model_id": node.resolved_model_id,
                    "resolved_model_family": node.resolved_model_family,
                    "tokens_in": node.tokens_in,
                    "tokens_out": node.tokens_out,
                    "cache_hit": node.cache_hit,
                    "billing": node.billing,
                },
            }
        )
    await event_queue.put(
        {
            "event": "finished",
            "data": {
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
        }
    )
_AUDIO_REF_RE = re.compile(
    r"\b(this audio|attached audio|the recording|this recording"
    r"|voice memo|audio clip|transcribe this)\b",
    re.IGNORECASE,
)


def check_modality_inputs(req: QueryRequest, config: AppConfig) -> None:
    """Enforce missing_input (12U) and unsupported_modality (12AF) before invoking any model."""
    if req.audio_b64 is not None and not config.policy.features.asr:
        raise NeuroRouteError(
            ErrorCode.UNSUPPORTED_MODALITY,
            "Audio modality (ASR) is disabled in configuration.",
            status_code=400,
        )
    if req.image_b64 is not None and not config.policy.features.vision:
        raise NeuroRouteError(
            ErrorCode.UNSUPPORTED_MODALITY,
            "Vision modality is disabled in configuration.",
            status_code=400,
        )
    if req.image_b64 is None and _IMAGE_REF_RE.search(req.query):
        raise NeuroRouteError(
            ErrorCode.MISSING_INPUT,
            "Query references an image, but no image attachment was provided.",
            status_code=400,
        )
    if req.audio_b64 is None and _AUDIO_REF_RE.search(req.query):
        raise NeuroRouteError(
            ErrorCode.MISSING_INPUT,
            "Query references an audio recording, but no audio attachment was provided.",
            status_code=400,
        )


def _infer_provider_mode(trace: list[NodeResult]) -> ProviderMode:
    providers = {
        n.provider
        for n in trace
        if n.type in ("generate", "verify", "self_consistency", "vision_extract") and n.provider
    }
    if not providers:
        return "mock"
    if providers == {"mock"}:
        return "mock"
    if "mock" in providers:
        return "mixed"
    return "live"


async def run_fixed_pipeline(
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    store: RunStore | None = None,
    cache_namespace: str | None = None,
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
) -> QueryResponse:
    """Execute one of fixed_small, fixed_medium, fixed_large, or fixed_max."""
    if not req.query or not req.query.strip():
        raise NeuroRouteError(ErrorCode.EMPTY_QUERY, "Query cannot be empty.", status_code=400)

    check_modality_inputs(req, config)

    mode = req.mode
    if mode not in ("fixed_small", "fixed_medium", "fixed_large", "fixed_max"):
        raise ValueError(f"Unsupported fixed mode: {mode}")

    request_id = f"req_{uuid.uuid4().hex[:12]}"
    plan_id = f"plan_{uuid.uuid4().hex[:10]}"
    ns = cache_namespace or mode
    cost_meter = CostMeter(config.policy.fixed_costs)
    budget = req.budget or config.policy.budget

    t_start = time.perf_counter()
    trace: list[NodeResult] = []
    plan_nodes: list[PlanNode] = []

    if mode in ("fixed_small", "fixed_medium", "fixed_large"):
        tier = {"fixed_small": "S", "fixed_medium": "M", "fixed_large": "L"}[mode]
        gen_node_spec = PlanNode(id="gen_1", type="generate", component=f"llm:{tier}")
        plan_nodes.append(gen_node_spec)

        gen_res = await run_generate(
            registry,
            cost_meter,
            node_id="gen_1",
            tier=tier,
            query=req.query,
            image_b64=req.image_b64,
            cache_namespace=ns,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)

        out = gen_res.output if isinstance(gen_res.output, dict) else {}
        answer = str(out.get("answer", ""))
        self_rep = out.get("self_report")
        score = float(self_rep) if isinstance(self_rep, int | float) else 0.5
        v_status: VerificationStatus = "skipped"

        conf_report = ConfidenceReport(
            estimated_correctness_score=round(score, 4),
            signals={"self_report": score} if self_rep is not None else {},
            weights_used={"self_report": 1.0} if self_rep is not None else {},
            decision="accept",
            reason=f"Fixed pipeline ({mode}) without verification.",
            calibrated=False,
            verification_status=v_status,
            generator_resolved_family=gen_res.resolved_model_family,
            verifier_resolved_family=None,
        )
    else:
        # fixed_max: retrieve (inject only relevant chunks from allowed collection) -> L -> V
        ret_spec = PlanNode(id="ret_1", type="retrieve", component="retriever:zentara_kb")
        gen_spec = PlanNode(
            id="gen_1",
            type="generate",
            component="llm:L",
            depends_on=["ret_1"],
        )
        ver_spec = PlanNode(
            id="ver_1",
            type="verify",
            component="llm:V",
            depends_on=["gen_1"],
        )
        plan_nodes.extend([ret_spec, gen_spec, ver_spec])

        t_ret = time.perf_counter()
        domain_risk = "high" if is_restricted_domain_query(req.query) else "low"
        chunks = retriever.retrieve(
            req.query,
            filter_below_threshold=True,
            domain_risk=domain_risk,
        )
        ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 3)
        chunk_dicts: list[dict[str, Any]] = [c.to_dict() for c in chunks]

        ret_res = NodeResult(
            node_id="ret_1",
            type="retrieve",
            component="retriever:zentara_kb",
            status="done",
            output={"chunks": chunk_dicts, "n_injected": len(chunk_dicts)},
            cost_units=cost_meter.fixed_component_cost("retrieve"),
            original_inference_latency_ms=ret_ms,
            node_wall_clock_ms=ret_ms,
            provider="local",
            billing="free",
        )
        trace.append(ret_res)

        gen_res = await run_generate(
            registry,
            cost_meter,
            node_id="gen_1",
            tier="L",
            query=req.query,
            context_chunks=chunk_dicts,
            image_b64=req.image_b64,
            cache_namespace=ns,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)

        out = gen_res.output if isinstance(gen_res.output, dict) else {}
        answer = str(out.get("answer", ""))
        self_rep = out.get("self_report")

        ver_res, v_status = await run_verify(
            registry,
            cost_meter,
            node_id="ver_1",
            query=req.query,
            answer=answer,
            generator_resolved_family=gen_res.resolved_model_family,
            verifies_attempt_id=gen_res.attempt_id,
            context_chunks=chunk_dicts,
            cache_namespace=ns,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(ver_res)

        ver_out = ver_res.output if isinstance(ver_res.output, dict) else {}
        ver_score = float(ver_out.get("score", 0.5))
        signals: dict[str, float] = {"verifier": ver_score}
        weights: dict[str, float] = {"verifier": 1.0}
        if isinstance(self_rep, int | float):
            signals["self_report"] = float(self_rep)
            weights = {"verifier": 0.89, "self_report": 0.11}
            score = round(0.89 * ver_score + 0.11 * float(self_rep), 4)
        else:
            score = round(ver_score, 4)

        conf_report = ConfidenceReport(
            estimated_correctness_score=score,
            signals=signals,
            weights_used=weights,
            decision="accept",
            reason=f"Fixed max pipeline completed with verification_status={v_status}.",
            calibrated=False,
            verification_status=v_status,
            generator_resolved_family=gen_res.resolved_model_family,
            verifier_resolved_family=ver_res.resolved_model_family,
        )

    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    totals = cost_meter.summarize(
        trace,
        request_wall_clock_ms=wall_ms,
        attempt_dags=[plan_nodes],
    )
    plan = ExecutionPlan(
        plan_id=plan_id,
        nodes=plan_nodes,
        escalation_ladder=[],
        budget=budget,
        stop_policy=StopPolicy(
            epsilon=config.policy.epsilon,
            tau_accept=config.policy.tau_accept.get("low", 0.70),
            tau_abstain=config.policy.tau_abstain,
        ),
        rationale=[f"Fixed baseline pipeline: {mode}"],
    )

    resp = QueryResponse(
        request_id=request_id,
        mode=mode,
        answer=answer,
        abstained=False,
        low_confidence=False,
        estimated_correctness_score=conf_report.estimated_correctness_score,
        confidence_report=conf_report,
        estimate=None,
        plan=plan,
        trace=trace,
        estimated_correctness_history=[conf_report.estimated_correctness_score],
        escalations=[],
        artifact_status=config.artifact_status,
        verification_status=conf_report.verification_status,
        totals=totals,
        provider_mode=_infer_provider_mode(trace),
    )

    if store is not None:
        store.save_run(req.query, resp)
    await emit_response_sse(event_queue, resp)
    return resp

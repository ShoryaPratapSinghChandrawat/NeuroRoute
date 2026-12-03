"""B5 Static-rules baseline (Section 8, Phase 2 Task 9).

Hand-written if/else rules: no learning, no confidence checks, no escalation.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any

from neuroroute.baselines.fixed import (
    _infer_provider_mode,
    build_failed_generation_confidence,
    check_modality_inputs,
    emit_finished,
    emit_node_finished,
    emit_node_started,
    emit_plan_created,
    execute_checked_generate,
)
from neuroroute.components.calculator import calculate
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
    QueryRequest,
    QueryResponse,
    StopPolicy,
    VerificationStatus,
)
from neuroroute.executor.executor import _extract_calc_expr
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore

_MATH_RE = re.compile(r"[+\-*/%]|\b(percent|sum|product|average|sqrt|plus|minus)\b", re.IGNORECASE)
_KB_RE = re.compile(r"\b(zentara|refund|sla|uptime|onboarding|retention|overage)\b", re.IGNORECASE)


async def run_static_rules(
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    store: RunStore | None = None,
    cache_namespace: str = "static_rules",
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
) -> QueryResponse:
    """Execute the B5 static-rules baseline."""
    if not req.query or not req.query.strip():
        raise NeuroRouteError(ErrorCode.EMPTY_QUERY, "Query cannot be empty.", status_code=400)
    check_modality_inputs(req, config)

    request_id = f"req_{uuid.uuid4().hex[:12]}"
    plan_id = f"plan_{uuid.uuid4().hex[:10]}"
    cost_meter = CostMeter(config.policy.fixed_costs)
    t_start = time.perf_counter()

    tokens = req.query.split()
    is_risk = is_restricted_domain_query(req.query)
    is_math = bool(_MATH_RE.search(req.query)) and any(c.isdigit() for c in req.query)
    is_kb = bool(_KB_RE.search(req.query)) and not is_risk

    trace: list[NodeResult] = []
    plan_nodes: list[PlanNode] = []
    ctx_chunks: list[dict] = []
    v_status: VerificationStatus = "skipped"
    ver_fam: str | None = None
    abstained = False
    abstention_reason = None
    low_confidence = False

    if is_risk:
        tier = "L"
        plan_nodes.append(PlanNode(id="gen_1", type="generate", component="llm:L"))
        plan_nodes.append(
            PlanNode(id="ver_1", type="verify", component="llm:V", depends_on=["gen_1"])
        )
        await emit_plan_created(event_queue, plan_id=plan_id, plan_nodes=plan_nodes)

        gen_res, answer, self_rep, gen_failed = await execute_checked_generate(
            registry,
            cost_meter,
            event_queue=event_queue,
            node_id="gen_1",
            tier="L",
            query=req.query,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)
        if not gen_failed:
            await emit_node_started(
                event_queue,
                node_id="ver_1",
                node_type="verify",
                component="llm:V",
            )
            ver_res, v_status = await run_verify(
                registry,
                cost_meter,
                node_id="ver_1",
                query=req.query,
                answer=answer,
                generator_resolved_family=gen_res.resolved_model_family,
                verifies_attempt_id=gen_res.attempt_id,
                cache_namespace=cache_namespace,
                strict_live=strict_live,
                allow_mock_fallback=allow_mock_fallback,
                scenario_context=scenario_context,
            )
            trace.append(ver_res)
            await emit_node_finished(event_queue, ver_res)
            ver_fam = ver_res.resolved_model_family
    elif is_kb:
        tier = "M"
        plan_nodes.append(PlanNode(id="ret_1", type="retrieve", component="retriever:zentara_kb"))
        plan_nodes.append(
            PlanNode(id="gen_1", type="generate", component="llm:M", depends_on=["ret_1"])
        )
        await emit_plan_created(event_queue, plan_id=plan_id, plan_nodes=plan_nodes)

        await emit_node_started(
            event_queue,
            node_id="ret_1",
            node_type="retrieve",
            component="retriever:zentara_kb",
        )
        t0 = time.perf_counter()
        chunks = [c.to_dict() for c in retriever.retrieve(req.query, filter_below_threshold=True)]
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        ret_node = NodeResult(
            node_id="ret_1",
            type="retrieve",
            component="retriever:zentara_kb",
            status="done",
            output={"chunks": chunks},
            cost_units=cost_meter.fixed_component_cost("retrieve"),
            original_inference_latency_ms=ms,
            node_wall_clock_ms=ms,
            provider="local",
            billing="free",
        )
        trace.append(ret_node)
        await emit_node_finished(event_queue, ret_node)
        ctx_chunks = chunks
        gen_res, answer, self_rep, gen_failed = await execute_checked_generate(
            registry,
            cost_meter,
            event_queue=event_queue,
            node_id="gen_1",
            tier="M",
            query=req.query,
            context_chunks=ctx_chunks or None,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)
    elif is_math:
        tier = "M"
        plan_nodes.append(PlanNode(id="tool_1", type="tool_call", component="tool:calculator"))
        plan_nodes.append(
            PlanNode(id="gen_1", type="generate", component="llm:M", depends_on=["tool_1"])
        )
        await emit_plan_created(event_queue, plan_id=plan_id, plan_nodes=plan_nodes)

        await emit_node_started(
            event_queue,
            node_id="tool_1",
            node_type="tool_call",
            component="tool:calculator",
        )
        t0 = time.perf_counter()
        try:
            calc_out = calculate(_extract_calc_expr(req.query))
            c_status = "done"
            c_err = None
        except Exception as exc:
            calc_out = None
            c_status = "failed"
            c_err = str(exc)
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        tool_node = NodeResult(
            node_id="tool_1",
            type="tool_call",
            component="tool:calculator",
            status=c_status,
            output=calc_out,
            error=c_err,
            cost_units=cost_meter.fixed_component_cost("calculator"),
            original_inference_latency_ms=ms,
            node_wall_clock_ms=ms,
            provider="local",
            billing="free",
        )
        trace.append(tool_node)
        await emit_node_finished(event_queue, tool_node)
        if calc_out:
            ctx_chunks = [{"doc": "tool", "chunk_id": "calc", "text": str(calc_out)}]
        gen_res, answer, self_rep, gen_failed = await execute_checked_generate(
            registry,
            cost_meter,
            event_queue=event_queue,
            node_id="gen_1",
            tier="M",
            query=req.query,
            context_chunks=ctx_chunks or None,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)
    else:
        tier = "S" if len(tokens) < 12 else "M"
        plan_nodes.append(PlanNode(id="gen_1", type="generate", component=f"llm:{tier}"))
        await emit_plan_created(event_queue, plan_id=plan_id, plan_nodes=plan_nodes)

        gen_res, answer, self_rep, gen_failed = await execute_checked_generate(
            registry,
            cost_meter,
            event_queue=event_queue,
            node_id="gen_1",
            tier=tier,
            query=req.query,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        trace.append(gen_res)

    if gen_failed:
        abstained = True
        abstention_reason = "below_tau_abstain"
        low_confidence = True
        conf = build_failed_generation_confidence(gen_res)
    else:
        score = float(self_rep) if self_rep is not None else 0.5
        conf = ConfidenceReport(
            estimated_correctness_score=round(score, 4),
            signals={"self_report": score},
            weights_used={"self_report": 1.0},
            decision="accept",
            reason=f"Static rules baseline (B5) selected tier {tier}.",
            calibrated=False,
            verification_status=v_status,
            generator_resolved_family=gen_res.resolved_model_family,
            verifier_resolved_family=ver_fam,
        )

    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    totals = cost_meter.summarize(trace, request_wall_clock_ms=wall_ms, attempt_dags=[plan_nodes])
    exec_plan = ExecutionPlan(
        plan_id=plan_id,
        nodes=plan_nodes,
        escalation_ladder=[],
        budget=req.budget or config.policy.budget,
        stop_policy=StopPolicy(),
        rationale=[f"Static rules (B5): tier={tier}, kb={is_kb}, math={is_math}, risk={is_risk}"],
    )
    resp = QueryResponse(
        request_id=request_id,
        mode="static_rules",
        answer=answer,
        abstained=abstained,
        abstention_reason=abstention_reason,
        low_confidence=low_confidence,
        estimated_correctness_score=conf.estimated_correctness_score,
        confidence_report=conf,
        estimate=None,
        plan=exec_plan,
        trace=trace,
        estimated_correctness_history=[conf.estimated_correctness_score],
        escalations=[],
        artifact_status=config.artifact_status,
        verification_status=conf.verification_status,
        totals=totals,
        provider_mode=_infer_provider_mode(trace),
    )
    if store is not None:
        store.save_run(req.query, resp)
    await emit_finished(event_queue, resp)
    return resp

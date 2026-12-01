"""Async topological DAG executor with parallelism, timeouts, budgets, and SSE events."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from neuroroute.components.calculator import calculate
from neuroroute.components.date_math import days_between, today_iso
from neuroroute.components.generate import run_generate
from neuroroute.components.retriever import HybridRetriever, is_restricted_domain_query
from neuroroute.components.verifier import run_grounding_check, run_verify
from neuroroute.components.vision import run_vision_extract
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    NodeResult,
    PlanNode,
    QueryRequest,
    VerificationStatus,
)
from neuroroute.executor.budget import BudgetTracker
from neuroroute.executor.graph import topological_layers
from neuroroute.providers.registry import ProviderRegistry

_CALC_EXTRACT_RE = re.compile(
    r"(?:\d+(?:,\d{3})*(?:\.\d+)?\s*%\s*of\s*\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*(?:plus|minus|\+|-)\s*\d+(?:,\d{3})*(?:\.\d+)?)?)"
    r"|(?:\d+(?:\.\d+)?\s*(?:km|m|cm|kg|g|lb|mi|ft|in|hr|min|s|c|f)\s+(?:to|in)\s+"
    r"(?:km|m|cm|kg|g|lb|mi|ft|in|hr|min|s|c|f))"
    r"|(?:[\d\.\(\)\s]+(?:[+\-*/^]|sqrt)[\d\.\(\)\s+\-*/^]+)",
    re.IGNORECASE,
)


def _extract_calc_expr(query: str) -> str:
    m = _CALC_EXTRACT_RE.search(query)
    if not m:
        return query
    expr = m.group(0).strip().replace(",", "")
    expr = re.sub(r"\bplus\b", "+", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bminus\b", "-", expr, flags=re.IGNORECASE)
    return expr


async def _emit(
    queue: asyncio.Queue[dict[str, Any]] | None, event: str, data: dict[str, Any]
) -> None:
    if queue is not None:
        await queue.put({"event": event, "data": data})


async def execute_dag(
    nodes: list[PlanNode],
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    budget_tracker: BudgetTracker,
    cost_meter: CostMeter,
    *,
    risk: str = "low",
    cache_namespace: str = "adaptive",
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
    cached_context: dict[str, Any] | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
    node_timeout_s: float = 30.0,
) -> tuple[list[NodeResult], dict[str, Any]]:
    """Execute a DAG of PlanNodes in topological layers with parallel asyncio.gather."""
    layers = topological_layers(nodes)
    results: list[NodeResult] = []
    shared: dict[str, Any] = dict(cached_context or {})
    shared.setdefault("chunks", [])
    shared.setdefault("tool_outputs", {})
    shared.setdefault("vision_output", None)
    shared.setdefault("verification_status", "skipped")

    async def run_one(node: PlanNode) -> NodeResult:
        is_model = node.type in (
            "generate",
            "verify",
            "grounding_check",
            "self_consistency",
            "vision_extract",
        )
        is_tool = node.type == "tool_call"
        est_cu = 0.05 if node.type == "retrieve" else (0.01 if is_tool else 0.5)

        await _emit(
            event_queue,
            "node_started",
            {"node_id": node.id, "type": node.type, "component": node.component},
        )

        try:
            reserved_cu = await budget_tracker.reserve_node(
                is_model_call=is_model,
                is_tool_call=is_tool,
                estimated_cost_units=est_cu,
            )
        except NeuroRouteError as exc:
            skipped = NodeResult(
                node_id=node.id,
                type=node.type,
                component=node.component,
                status="skipped",
                error=exc.message,
            )
            await _emit(
                event_queue,
                "node_finished",
                {"node_id": node.id, "status": "skipped", "error": exc.message},
            )
            return skipped

        timeout = min(node_timeout_s, max(0.5, budget_tracker.remaining_ms() / 1000.0))
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(
                _dispatch_node(
                    node,
                    req,
                    config,
                    registry,
                    retriever,
                    cost_meter,
                    shared,
                    risk=risk,
                    cache_namespace=cache_namespace,
                    strict_live=strict_live,
                    allow_mock_fallback=allow_mock_fallback,
                    scenario_context=scenario_context,
                ),
                timeout=timeout,
            )
            await budget_tracker.reconcile_cost(reserved_cu, res.cost_units)
            await _emit(
                event_queue,
                "node_finished",
                {
                    "node_id": res.node_id,
                    "type": res.type,
                    "component": res.component,
                    "status": res.status,
                    "cost_units": res.cost_units,
                    "latency_ms": res.original_inference_latency_ms,
                    "original_inference_latency_ms": res.original_inference_latency_ms,
                    "node_wall_clock_ms": res.node_wall_clock_ms,
                    "provider": res.provider,
                    "resolved_model_id": res.resolved_model_id,
                    "resolved_model_family": res.resolved_model_family,
                    "tokens_in": res.tokens_in,
                    "tokens_out": res.tokens_out,
                    "cache_hit": res.cache_hit,
                    "billing": res.billing,
                },
            )
            return res
        except NeuroRouteError as exc:
            await budget_tracker.reconcile_cost(reserved_cu, 0.0)
            if exc.code == ErrorCode.PAID_PROVIDER_BLOCKED:
                raise
            failed = NodeResult(
                node_id=node.id,
                type=node.type,
                component=node.component,
                status="failed",
                node_wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=exc.message,
            )
            await _emit(
                event_queue,
                "node_finished",
                {"node_id": node.id, "status": "failed", "error": exc.message},
            )
            return failed
        except Exception as exc:
            await budget_tracker.reconcile_cost(reserved_cu, 0.0)
            err_msg = str(exc) or type(exc).__name__
            failed = NodeResult(
                node_id=node.id,
                type=node.type,
                component=node.component,
                status="failed",
                node_wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=err_msg,
            )
            await _emit(
                event_queue,
                "node_finished",
                {"node_id": node.id, "status": "failed", "error": err_msg},
            )
            return failed

    for layer in layers:
        layer_results = await asyncio.gather(*(run_one(n) for n in layer))
        results.extend(layer_results)

    return results, shared


async def _dispatch_node(
    node: PlanNode,
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    cost_meter: CostMeter,
    shared: dict[str, Any],
    *,
    risk: str,
    cache_namespace: str,
    strict_live: bool,
    allow_mock_fallback: bool,
    scenario_context: MockScenarioContext | None,
) -> NodeResult:
    if node.type == "retrieve":
        t0 = time.perf_counter()
        eff_risk = "high" if (risk == "high" or is_restricted_domain_query(req.query)) else risk
        chunks = retriever.retrieve(req.query, filter_below_threshold=True, domain_risk=eff_risk)
        chunk_dicts = [c.to_dict() for c in chunks]
        shared["chunks"] = chunk_dicts
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return NodeResult(
            node_id=node.id,
            type="retrieve",
            component=node.component,
            status="done",
            output={"chunks": chunk_dicts, "n_injected": len(chunk_dicts)},
            cost_units=cost_meter.fixed_component_cost("retrieve"),
            original_inference_latency_ms=ms,
            node_wall_clock_ms=ms,
            provider="local",
            billing="free",
        )

    if node.type == "tool_call":
        t0 = time.perf_counter()
        tool_name = node.params.get("tool", "calculator")
        if tool_name == "calculator":
            expr = _extract_calc_expr(req.query)
            out = calculate(expr)
            shared["tool_outputs"]["calculator"] = out
            cu = cost_meter.fixed_component_cost("calculator")
        else:
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", req.query)
            out = days_between(dates[0], dates[1]) if len(dates) >= 2 else today_iso()
            shared["tool_outputs"]["date_math"] = out
            cu = cost_meter.fixed_component_cost("date_math")
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return NodeResult(
            node_id=node.id,
            type="tool_call",
            component=node.component,
            status="done",
            output=out,
            cost_units=cu,
            original_inference_latency_ms=ms,
            node_wall_clock_ms=ms,
            provider="local",
            billing="free",
        )

    if node.type == "vision_extract":
        assert req.image_b64 is not None
        res = await run_vision_extract(
            registry,
            cost_meter,
            node_id=node.id,
            query=req.query,
            image_b64=req.image_b64,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        shared["vision_output"] = res.output
        return res

    if node.type == "generate":
        tier = str(node.params.get("tier", "M"))
        ctx_chunks = list(shared.get("chunks", []))
        if shared.get("tool_outputs"):
            ctx_chunks.append(
                {
                    "doc": "tool_output",
                    "chunk_id": "tools",
                    "text": f"Tool results: {shared['tool_outputs']}",
                }
            )
        if shared.get("vision_output"):
            ctx_chunks.append(
                {
                    "doc": "vision_extract",
                    "chunk_id": "vis_1",
                    "text": f"Image description: {shared['vision_output']}",
                }
            )
        res = await run_generate(
            registry,
            cost_meter,
            node_id=node.id,
            tier=tier,
            query=req.query,
            context_chunks=ctx_chunks or None,
            image_b64=req.image_b64,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        shared["last_gen"] = res
        return res

    if node.type == "verify":
        last_gen: NodeResult | None = shared.get("last_gen")
        if last_gen is None or last_gen.status != "done":
            shared["verification_status"] = "failed"
            return NodeResult(
                node_id=node.id,
                type="verify",
                component=node.component,
                status="failed",
                error="No successful generator attempt to verify.",
            )
        gen_out = last_gen.output if isinstance(last_gen.output, dict) else {}
        answer = str(gen_out.get("answer", ""))
        ver_node, v_status = await run_verify(
            registry,
            cost_meter,
            node_id=node.id,
            query=req.query,
            answer=answer,
            generator_resolved_family=last_gen.resolved_model_family,
            verifies_attempt_id=last_gen.attempt_id,
            context_chunks=shared.get("chunks") or None,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        v_typed: VerificationStatus = v_status
        shared["last_ver"] = ver_node
        shared["verification_status"] = v_typed
        return ver_node

    if node.type == "grounding_check":
        last_gen = shared.get("last_gen")
        if last_gen is None or last_gen.status != "done":
            return NodeResult(
                node_id=node.id,
                type="grounding_check",
                component=node.component,
                status="failed",
                error="No successful generator attempt for grounding check.",
            )
        gen_out = last_gen.output if isinstance(last_gen.output, dict) else {}
        answer = str(gen_out.get("answer", ""))
        gnd_node, gnd_score = await run_grounding_check(
            registry,
            cost_meter,
            node_id=node.id,
            query=req.query,
            answer=answer,
            chunks=shared.get("chunks", []),
            verifies_attempt_id=last_gen.attempt_id,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
        )
        shared["grounding_score"] = gnd_score
        shared["last_gnd"] = gnd_node
        return gnd_node

    raise ValueError(f"Unsupported node type: {node.type}")

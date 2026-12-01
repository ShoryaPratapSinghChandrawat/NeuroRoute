"""Deterministic dev-only forced_escalation demo (12Q, Phase 2 Task 11)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ComplexityEstimate,
    ExecutionPlan,
    PlanNode,
    QueryRequest,
    QueryResponse,
    StopPolicy,
)
from neuroroute.executor.escalation import run_with_escalation
from neuroroute.executor.executor import _emit
from neuroroute.providers.base import GenerationRequest, GenerationResult
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore


class _ScriptedEscalationMockProvider(MockProvider):
    """Deterministic mock provider injecting low verifier scores on S and M, high on L."""

    def __init__(self) -> None:
        super().__init__(default_seed=99)
        self._verify_calls = 0

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        res = await super().generate(req)
        if req.is_verifier or req.tier.upper() == "V":
            self._verify_calls += 1
            if self._verify_calls == 1:
                payload = {
                    "verdict": "unsupported",
                    "score": 0.32,
                    "issues": ["Simulated low verifier confidence on tier S."],
                }
            elif self._verify_calls == 2:
                payload = {
                    "verdict": "uncertain",
                    "score": 0.52,
                    "issues": ["Simulated borderline verifier confidence on tier M."],
                }
            else:
                payload = {
                    "verdict": "supported",
                    "score": 0.94,
                    "issues": [],
                }
            res.text = json.dumps(payload)
        return res


async def run_forced_escalation_demo(
    config: AppConfig,
    retriever: HybridRetriever,
    *,
    store: RunStore | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
) -> QueryResponse:
    """Run deterministic S -> M -> L forced escalation via dependency injection (12Q)."""
    demo_query = "Explain the trade-offs between eventual consistency and linearizability."
    req = QueryRequest(query=demo_query, mode="adaptive")

    # Isolated mock registry with cache disabled so scripted verifier scores fire cleanly
    demo_cfg = config.model_copy(update={"provider_mode": "mock", "cache_enabled": False})
    scripted_mock = _ScriptedEscalationMockProvider()
    demo_reg = ProviderRegistry(demo_cfg, mock_provider=scripted_mock)
    cost_meter = CostMeter(demo_cfg.policy.fixed_costs)

    est = ComplexityEstimate(
        complexity=0.45,
        risk="medium",
        predicted_tier="S",
        estimated_correctness_score={"S": 0.65, "M": 0.80, "L": 0.92},
        needs_retrieval=False,
        rationale=["Forced-escalation dev demo starting at tier S with verifier."],
    )
    exec_plan = ExecutionPlan(
        plan_id=f"plan_demo_{uuid.uuid4().hex[:8]}",
        nodes=[
            PlanNode(id="gen_1", type="generate", component="llm:S", params={"tier": "S"}),
            PlanNode(
                id="ver_1",
                type="verify",
                component="llm:V",
                params={"verification_mode": "verify"},
                depends_on=["gen_1"],
            ),
        ],
        escalation_ladder=["M", "L", "L+verify"],
        budget=demo_cfg.policy.budget,
        stop_policy=StopPolicy(
            epsilon=demo_cfg.policy.epsilon,
            tau_accept=demo_cfg.policy.tau_accept.get("medium", 0.78),
            tau_abstain=demo_cfg.policy.tau_abstain,
        ),
        rationale=["Deterministic S -> M -> L forced escalation demo (12Q)."],
    )

    t_start = time.perf_counter()
    outcome = await run_with_escalation(
        exec_plan,
        est,
        req,
        demo_cfg,
        demo_reg,
        retriever,
        cost_meter,
        cache_namespace="demo_forced_escalation",
        event_queue=event_queue,
    )
    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
    totals = cost_meter.summarize(
        outcome.trace,
        request_wall_clock_ms=wall_ms,
        attempt_dags=outcome.attempt_dags,
    )

    resp = QueryResponse(
        request_id=f"demo_{uuid.uuid4().hex[:10]}",
        mode="adaptive",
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
        artifact_status=demo_cfg.artifact_status,
        verification_status=outcome.confidence_report.verification_status,
        evidence_class=outcome.confidence_report.evidence_class,
        totals=totals,
        provider_mode="mock",
    )

    if store is not None:
        store.save_run(demo_query, resp)

    # Save replay trace file (12Q); honor NEUROROUTE_REPLAY_OUTPUT_PATH in tests to avoid
    # polluting the tracked results/forced_escalation_replay.json fixture.
    import os
    from pathlib import Path

    env_replay = os.environ.get("NEUROROUTE_REPLAY_OUTPUT_PATH")
    replay_path = (
        Path(env_replay)
        if env_replay
        else config.project_root / "results" / "forced_escalation_replay.json"
    )
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(resp.model_dump_json(indent=2) + "\n", encoding="utf-8")

    await _emit(
        event_queue,
        "finished",
        {
            "request_id": resp.request_id,
            "escalations": [e.model_dump() for e in resp.escalations],
            "estimated_correctness_score": resp.estimated_correctness_score,
        },
    )
    return resp

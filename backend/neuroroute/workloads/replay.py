"""Workload Replay Engine: execute saved workload collections across routing strategies."""

from __future__ import annotations

import statistics
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.baselines.static_rules import run_static_rules
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import NeuroRouteError, PublicMode, QueryRequest, QueryResponse
from neuroroute.eval.graders import grade_exact, grade_keywords, grade_numeric, grade_regex
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive
from neuroroute.storage.db import RunStore
from neuroroute.workloads.schemas import (
    ReplayCandidateSummary,
    ReplayGradeOutcome,
    ReplayItemOutcome,
    ReplayRunDetail,
    WorkloadCollectionDetail,
    WorkloadRecord,
)

StrategyExecutor = Callable[[QueryRequest], Awaitable[QueryResponse]]


def _grade_workload_answer(
    record: WorkloadRecord,
    answer: str,
) -> ReplayGradeOutcome | None:
    """Apply existing deterministic graders ONLY when explicit criteria or expected_answer exist."""
    if record.evaluation_criteria is not None:
        crit = record.evaluation_criteria
        if crit.grader == "exact":
            ok, score, detail = grade_exact(answer, crit.expected)
        elif crit.grader == "numeric":
            ok, score, detail = grade_numeric(answer, crit.expected, tolerance=crit.tolerance)
        elif crit.grader == "keywords":
            ok, score, detail = grade_keywords(answer, crit.expected)
        else:
            ok, score, detail = grade_regex(answer, crit.expected)
        return ReplayGradeOutcome(
            grader=crit.grader,
            passed=ok,
            score=score,
            detail=detail,
        )
    if record.expected_answer is not None:
        ok, score, detail = grade_exact(answer, record.expected_answer)
        return ReplayGradeOutcome(
            grader="exact",
            passed=ok,
            score=score,
            detail=detail,
        )
    return None


def _execution_kind_for(provider_mode: str) -> Literal["simulated_mock", "live_provider"]:
    return "simulated_mock" if provider_mode == "mock" else "live_provider"


def _summarize_trace(response: QueryResponse) -> tuple[
    list[str],
    list[str],
    int,
    int,
    bool,
    list[dict[str, Any]],
]:
    resolved_tiers: list[str] = []
    resolved_models: list[str] = []
    tokens_in = 0
    tokens_out = 0
    fallback_occurred = False
    trace_summary: list[dict[str, Any]] = []

    for node in response.trace:
        tokens_in += int(node.tokens_in or 0)
        tokens_out += int(node.tokens_out or 0)
        if node.component and node.type in ("llm", "verifier", "vision"):
            tier_label = node.component
            if tier_label not in resolved_tiers:
                resolved_tiers.append(tier_label)
        if node.resolved_model_id and node.resolved_model_id not in resolved_models:
            resolved_models.append(node.resolved_model_id)
        if node.status in ("fallback", "degraded") or (
            node.error is not None and node.status != "ok"
        ):
            fallback_occurred = True
        trace_summary.append(
            {
                "node_id": node.node_id,
                "type": node.type,
                "component": node.component,
                "status": node.status,
                "provider": node.provider,
                "resolved_model_id": node.resolved_model_id,
                "tokens_in": node.tokens_in,
                "tokens_out": node.tokens_out,
                "cost_units": node.cost_units,
                "latency_ms": node.node_wall_clock_ms,
                "cache_hit": node.cache_hit,
                "error": node.error,
            }
        )

    return (
        resolved_tiers,
        resolved_models,
        tokens_in,
        tokens_out,
        fallback_occurred,
        trace_summary,
    )


def aggregate_candidate_outcomes(
    candidate_mode: PublicMode,
    outcomes: list[ReplayItemOutcome],
    execution_kind: Literal["simulated_mock", "live_provider"],
) -> ReplayCandidateSummary:
    """Aggregate per-workload outcomes into honest candidate comparison metrics."""
    succeeded = [o for o in outcomes if o.status == "completed"]
    failed = [o for o in outcomes if o.status == "failed"]

    latencies = [o.latency_ms for o in succeeded if o.latency_ms is not None]
    costs = [o.relative_cost_units for o in succeeded if o.relative_cost_units is not None]
    graded = [o for o in succeeded if o.grade is not None]
    passed = [o for o in graded if o.grade is not None and o.grade.passed]

    tier_dist: dict[str, int] = {}
    for o in succeeded:
        for t in o.resolved_tiers:
            tier_dist[t] = tier_dist.get(t, 0) + 1

    return ReplayCandidateSummary(
        candidate_mode=candidate_mode,
        execution_kind=execution_kind,
        total_workloads=len(outcomes),
        succeeded=len(succeeded),
        failed=len(failed),
        mean_latency_ms=round(statistics.mean(latencies), 3) if latencies else None,
        median_latency_ms=round(statistics.median(latencies), 3) if latencies else None,
        total_tokens_in=sum(o.tokens_in for o in succeeded),
        total_tokens_out=sum(o.tokens_out for o in succeeded),
        total_relative_cost_units=round(sum(costs), 6) if costs else None,
        mean_relative_cost_units=round(statistics.mean(costs), 6) if costs else None,
        abstention_count=sum(1 for o in succeeded if o.abstained),
        escalation_count=sum(o.escalation_count for o in succeeded),
        fallback_count=sum(1 for o in succeeded if o.fallback_occurred),
        graded_count=len(graded),
        passed_count=len(passed),
        pass_rate=round(len(passed) / len(graded), 4) if graded else None,
        tier_distribution=tier_dist,
    )


class WorkloadReplayService:
    """Executes a saved workload collection against one or more supported routing strategies."""

    def __init__(
        self,
        config: AppConfig,
        registry: ProviderRegistry,
        retriever: HybridRetriever,
        store: RunStore,
        *,
        executor_override: StrategyExecutor | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.retriever = retriever
        self.store = store
        self._executor_override = executor_override

    async def _run_strategy(self, req: QueryRequest) -> QueryResponse:
        if self._executor_override is not None:
            return await self._executor_override(req)
        if req.mode == "adaptive":
            return await run_adaptive(
                req,
                self.config,
                self.registry,
                self.retriever,
                store=None,
            )
        if req.mode == "static_rules":
            return await run_static_rules(
                req,
                self.config,
                self.registry,
                self.retriever,
                store=None,
            )
        return await run_fixed_pipeline(
            req,
            self.config,
            self.registry,
            self.retriever,
            store=None,
        )

    async def replay_collection(
        self,
        collection: WorkloadCollectionDetail,
        candidate_modes: list[PublicMode],
    ) -> ReplayRunDetail:
        """Replay every workload in `collection` against each unique candidate mode and persist."""
        deduped_modes: list[PublicMode] = []
        for mode in candidate_modes:
            if mode not in deduped_modes:
                deduped_modes.append(mode)

        replay_id = f"replay_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(UTC).isoformat()
        exec_kind = _execution_kind_for(self.config.provider_mode)

        outcomes: list[ReplayItemOutcome] = []
        summaries: list[ReplayCandidateSummary] = []

        for mode in deduped_modes:
            mode_outcomes: list[ReplayItemOutcome] = []
            for record in collection.records:
                query_text = record.primary_query()
                msg_count = len(record.messages)
                fidelity: Literal["single_turn", "flattened_role_prefixed_multi_turn"] = (
                    "single_turn"
                    if msg_count == 1 and record.messages[0].role == "user"
                    else "flattened_role_prefixed_multi_turn"
                )
                req = QueryRequest(query=query_text, mode=mode)
                try:
                    resp = await self._run_strategy(req)
                    (
                        resolved_tiers,
                        resolved_models,
                        tokens_in,
                        tokens_out,
                        fallback_occurred,
                        trace_summary,
                    ) = _summarize_trace(resp)
                    grade = _grade_workload_answer(record, resp.answer)
                    item_exec_kind = _execution_kind_for(resp.provider_mode)
                    raw_cn = getattr(resp.totals, "cache_neutral_latency_ms", None)
                    outcome = ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=mode,
                        status="completed",
                        provider_mode=resp.provider_mode,
                        execution_kind=item_exec_kind,
                        message_count=msg_count,
                        input_fidelity=fidelity,
                        request_id=resp.request_id,
                        answer=resp.answer,
                        abstained=resp.abstained,
                        abstention_reason=resp.abstention_reason,
                        low_confidence=resp.low_confidence,
                        verification_status=resp.verification_status,
                        latency_ms=round(resp.totals.request_wall_clock_ms, 3),
                        cache_neutral_latency_ms=(
                            round(float(raw_cn), 3) if raw_cn is not None else None
                        ),
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        relative_cost_units=round(resp.totals.relative_cost_units, 6),
                        resolved_tiers=resolved_tiers,
                        resolved_models=resolved_models,
                        escalation_count=len(resp.escalations),
                        fallback_occurred=fallback_occurred,
                        trace_summary=trace_summary,
                        grade=grade,
                    )
                except NeuroRouteError as exc:
                    outcome = ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=mode,
                        status="failed",
                        provider_mode=self.config.provider_mode,
                        execution_kind=exec_kind,
                        error_code=exc.code.value,
                        error_message=exc.message,
                    )
                except Exception as exc:
                    outcome = ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=mode,
                        status="failed",
                        provider_mode=self.config.provider_mode,
                        execution_kind=exec_kind,
                        error_code="replay_execution_error",
                        error_message=str(exc) or type(exc).__name__,
                    )
                mode_outcomes.append(outcome)
                outcomes.append(outcome)

            summaries.append(aggregate_candidate_outcomes(mode, mode_outcomes, exec_kind))

        total_failed = sum(s.failed for s in summaries)
        total_succeeded = sum(s.succeeded for s in summaries)
        if total_failed == 0:
            run_status: Literal["completed", "completed_with_errors", "failed"] = "completed"
        elif total_succeeded > 0:
            run_status = "completed_with_errors"
        else:
            run_status = "failed"

        detail = ReplayRunDetail(
            replay_id=replay_id,
            collection_id=collection.collection_id,
            collection_name=collection.name,
            collection_hash=collection.content_sha256,
            provider_mode=self.config.provider_mode,
            execution_kind=exec_kind,
            status=run_status,
            candidate_modes=deduped_modes,
            workload_count=len(collection.records),
            created_at=created_at,
            candidate_summaries=summaries,
            outcomes=outcomes,
            reproducibility={
                "collection_id": collection.collection_id,
                "collection_hash": collection.content_sha256,
                "candidate_modes": deduped_modes,
                "provider_mode": self.config.provider_mode,
                "execution_kind": exec_kind,
                "configured_tiers": {
                    tier: {
                        "provider": tcfg.provider,
                        "model_id": tcfg.model_id,
                        "family": tcfg.family,
                        "billing": tcfg.billing,
                    }
                    for tier, tcfg in self.config.models.tiers.items()
                },
            },
        )
        self.store.save_replay_run(detail.model_dump(mode="json"))
        return detail

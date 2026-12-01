"""Escalation state machine and termination rules (Section 5.5, 12D, 12AK)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from neuroroute.components.retriever import HybridRetriever
from neuroroute.components.verifier import compute_grounding_score
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ComplexityEstimate,
    ConfidenceReport,
    EscalationEvent,
    ExecutionPlan,
    MockScenarioContext,
    NodeResult,
    PlanNode,
    QueryRequest,
    VerificationStatus,
)
from neuroroute.executor.budget import BudgetTracker
from neuroroute.executor.confidence import compute_tool_agreement, score_attempt
from neuroroute.executor.executor import _emit, execute_dag
from neuroroute.providers.registry import ProviderRegistry


@dataclass
class EscalationOutcome:
    """Final output of the escalation loop."""

    answer: str
    abstained: bool
    low_confidence: bool
    confidence_report: ConfidenceReport
    trace: list[NodeResult]
    attempt_dags: list[list[PlanNode]]
    score_history: list[float]
    escalations: list[EscalationEvent]


async def run_with_escalation(
    plan: ExecutionPlan,
    est: ComplexityEstimate,
    req: QueryRequest,
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    cost_meter: CostMeter,
    *,
    cache_namespace: str = "adaptive",
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
    event_queue: asyncio.Queue[dict[str, Any]] | None = None,
    disable_escalation: bool = False,
) -> EscalationOutcome:
    """Execute the initial plan and escalate along the ladder until accepted or stopped."""
    budget_tracker = BudgetTracker(plan.budget)
    all_trace: list[NodeResult] = []
    attempt_dags: list[list[PlanNode]] = []
    score_history: list[float] = []
    escalations: list[EscalationEvent] = []

    current_nodes = list(plan.nodes)
    remaining_ladder = list(plan.escalation_ladder)
    cached_context: dict[str, Any] = {}
    attempt_idx = 0

    best_answer = ""
    best_report: ConfidenceReport | None = None
    best_score = -1.0

    await _emit(
        event_queue,
        "plan_created",
        {
            "plan_id": plan.plan_id,
            "nodes": [n.model_dump() for n in plan.nodes],
            "escalation_ladder": plan.escalation_ladder,
        },
    )

    while True:
        attempt_idx += 1
        attempt_dags.append(current_nodes)

        # Determine active tier and whether verification/grounding is planned
        gen_nodes = [n for n in current_nodes if n.type == "generate"]
        current_tier = str(gen_nodes[-1].params.get("tier", "S")) if gen_nodes else "S"
        ver_planned = any(n.type == "verify" for n in current_nodes)
        gnd_planned = any(n.type == "grounding_check" for n in current_nodes)

        nodes_res, shared = await execute_dag(
            current_nodes,
            req,
            config,
            registry,
            retriever,
            budget_tracker,
            cost_meter,
            risk=est.risk,
            cache_namespace=cache_namespace,
            strict_live=strict_live,
            allow_mock_fallback=allow_mock_fallback,
            scenario_context=scenario_context,
            cached_context=cached_context,
            event_queue=event_queue,
        )
        all_trace.extend(nodes_res)

        # Preserve reusable pre-generation outputs (retrieval, tools, vision)
        cached_context = {
            "chunks": shared.get("chunks", []),
            "tool_outputs": shared.get("tool_outputs", {}),
            "vision_output": shared.get("vision_output"),
        }

        last_gen: NodeResult | None = shared.get("last_gen")
        gen_failed = last_gen is None or last_gen.status != "done"
        gen_out = last_gen.output if (last_gen and isinstance(last_gen.output, dict)) else {}
        answer = str(gen_out.get("answer", ""))
        self_rep = gen_out.get("self_report")
        if not answer.strip():
            gen_failed = True

        last_ver: NodeResult | None = shared.get("last_ver")
        ver_out = last_ver.output if (last_ver and isinstance(last_ver.output, dict)) else {}
        ver_score = float(ver_out["score"]) if "score" in ver_out else None
        v_status: VerificationStatus = shared.get("verification_status", "skipped")

        grounding = (
            float(shared["grounding_score"])
            if "grounding_score" in shared and shared["grounding_score"] is not None
            else compute_grounding_score(answer, cached_context.get("chunks", []))
        )
        tool_agree = compute_tool_agreement(
            answer, cached_context.get("tool_outputs", {}).get("calculator")
        )

        report = score_attempt(
            risk=est.risk,
            verification_planned=ver_planned,
            grounding_planned=gnd_planned,
            router_estimate=est.estimated_correctness_score.get(current_tier, 0.5),
            verifier_score=ver_score,
            grounding_score=grounding,
            tool_agreement=tool_agree,
            self_report=float(self_rep) if isinstance(self_rep, int | float) else None,
            verification_status=v_status,
            generator_resolved_family=last_gen.resolved_model_family if last_gen else None,
            verifier_resolved_family=last_ver.resolved_model_family if last_ver else None,
            config=config,
        )
        if gen_failed:
            err_detail = (
                last_gen.error if (last_gen is not None and last_gen.error) else "empty output"
            )
            report = report.model_copy(
                update={
                    "estimated_correctness_score": 0.0,
                    "decision": "abstain" if est.risk == "high" else "escalate",
                    "reason": f"Generation attempt failed ({err_detail}); cannot accept.",
                }
            )
        score = report.estimated_correctness_score
        score_history.append(score)

        await _emit(
            event_queue,
            "confidence_checked",
            {
                "attempt": attempt_idx,
                "tier": current_tier,
                "estimated_correctness_score": score,
                "decision": report.decision,
                "verification_status": report.verification_status,
                "evidence_class": report.evidence_class,
            },
        )

        if not gen_failed and score >= best_score:
            best_score = score
            best_answer = answer
            best_report = report

        # 1. ACCEPT (never accept a failed/empty generation attempt)
        if not gen_failed and report.decision == "accept":
            return EscalationOutcome(
                answer=answer,
                abstained=False,
                low_confidence=False,
                confidence_report=report,
                trace=all_trace,
                attempt_dags=attempt_dags,
                score_history=score_history,
                escalations=escalations,
            )

        # 2. High-risk immediate abstention if verification unavailable/failed
        if est.risk == "high" and report.verification_status in (
            "verification_unavailable",
            "failed",
        ):
            abs_code = (
                "verification_failed"
                if report.verification_status == "failed"
                else "verification_unavailable"
            )
            abstain_msg = (
                "I cannot provide a reliable answer to this high-risk request because "
                f"independent verification is unavailable ({report.verification_status}). "
                "Please consult a qualified professional."
            )
            return EscalationOutcome(
                answer=abstain_msg,
                abstained=True,
                low_confidence=True,
                confidence_report=report.model_copy(
                    update={"decision": "abstain", "abstention_reason": abs_code}
                ),
                trace=all_trace,
                attempt_dags=attempt_dags,
                score_history=score_history,
                escalations=escalations,
            )

        # 3. Stop rules: disabled escalation, ladder exhausted, marginal gain < epsilon, or budget
        prev_score = score_history[-2] if len(score_history) >= 2 else None
        marginal_gain = (score - prev_score) if prev_score is not None else None

        stop_reason: str | None = None
        stop_code: str | None = None
        if disable_escalation:
            stop_reason = "Escalation disabled by ablation."
            stop_code = "below_tau_abstain"
        elif not remaining_ladder:
            stop_reason = "Escalation ladder exhausted."
            stop_code = "below_tau_accept_high" if est.risk == "high" else "below_tau_abstain"
        elif marginal_gain is not None and marginal_gain < plan.stop_policy.epsilon:
            stop_reason = (
                f"Marginal gain ({marginal_gain:.3f}) below epsilon ({plan.stop_policy.epsilon})."
            )
            stop_code = "no_gain_stop"
        elif not await budget_tracker.reserve_escalation():
            stop_reason = "Escalation or latency budget exhausted."
            stop_code = "budget_exhausted"

        if stop_reason is not None:
            final_rep = (best_report or report).model_copy()
            # Apply 5.5 / 12AK tau_abstain rule (also abstain if no attempt succeeded)
            if (
                best_report is None
                or est.risk == "high"
                or best_score < plan.stop_policy.tau_abstain
            ):
                typed_reason = (
                    "below_tau_accept_high"
                    if est.risk == "high"
                    and stop_code in ("below_tau_accept_high", "below_tau_abstain")
                    else (stop_code or "below_tau_abstain")
                )
                final_rep.decision = "abstain"
                final_rep.abstention_reason = typed_reason  # type: ignore[assignment]
                final_rep.reason = (
                    f"{stop_reason} Abstained ({typed_reason}, best_score={best_score:.3f})."
                )
                abstain_ans = (
                    "I am abstaining from answering because confidence is below the required "
                    "threshold. Please consult a qualified professional or authoritative source."
                )
                return EscalationOutcome(
                    answer=abstain_ans,
                    abstained=True,
                    low_confidence=True,
                    confidence_report=final_rep,
                    trace=all_trace,
                    attempt_dags=attempt_dags,
                    score_history=score_history,
                    escalations=escalations,
                )
            final_rep.reason = f"{stop_reason} Returning best attempt with low_confidence=true."
            return EscalationOutcome(
                answer=best_answer,
                abstained=False,
                low_confidence=True,
                confidence_report=final_rep,
                trace=all_trace,
                attempt_dags=attempt_dags,
                score_history=score_history,
                escalations=escalations,
            )

        # 4. ESCALATE to next rung
        next_rung = remaining_ladder.pop(0)
        next_tier = "L" if next_rung.startswith("L") else next_rung
        added: list[str] = []
        next_nodes: list[PlanNode] = []
        pre_deps: list[str] = []

        # Add retrieval if grounding was low, retrieval not yet run, and domain allows it
        if (
            not cached_context.get("chunks")
            and est.risk != "high"
            and (grounding is None or grounding < 0.5)
            and next_rung == "L+verify"
        ):
            ret_id = f"ret_{attempt_idx + 1}"
            next_nodes.append(
                PlanNode(
                    id=ret_id,
                    type="retrieve",
                    component=f"retriever:{config.retrieval.collection_name}",
                )
            )
            pre_deps.append(ret_id)
            added.append("retrieve")

        gen_id = f"gen_{attempt_idx + 1}"
        next_nodes.append(
            PlanNode(
                id=gen_id,
                type="generate",
                component=f"llm:{next_tier}",
                params={"tier": next_tier},
                depends_on=pre_deps,
            )
        )

        # Always add independent verification on escalated rungs
        ver_id = f"ver_{attempt_idx + 1}"
        next_nodes.append(
            PlanNode(
                id=ver_id,
                type="verify",
                component="llm:V",
                params={"verification_mode": "verify"},
                depends_on=[gen_id],
            )
        )
        if not ver_planned:
            added.append("verify")

        esc_event = EscalationEvent(
            from_tier=current_tier,
            to_tier=next_rung,
            reason=report.reason,
            estimated_correctness_score_before=score,
            added_components=added,
        )
        escalations.append(esc_event)
        await _emit(event_queue, "escalated", esc_event.model_dump())
        current_nodes = next_nodes

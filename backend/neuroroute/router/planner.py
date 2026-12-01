"""Dynamic DAG execution planner (Section 5.2, Phase 2 Task 3, 12C, 12AK)."""

from __future__ import annotations

import uuid

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import (
    BudgetSpec,
    ComplexityEstimate,
    ExecutionPlan,
    PlanNode,
    QueryRequest,
    StopPolicy,
)

_LADDER_ORDER = ["S", "M", "L", "L+verify"]


def _scale_budget(base: BudgetSpec, complexity: float, risk: str) -> BudgetSpec:
    """Scale budget from 0.5 (low complexity) to 1.0 (high complexity/risk) within global caps."""
    factor = 1.0 if risk == "high" else (0.5 + 0.5 * max(0.0, min(1.0, complexity)))
    return BudgetSpec(
        max_total_nodes=max(4, int(round(base.max_total_nodes * factor))),
        max_model_calls=max(2, int(round(base.max_model_calls * factor))),
        max_tool_calls=max(1, int(round(base.max_tool_calls * factor))),
        max_escalations=base.max_escalations,
        max_cost_units=round(max(5.0, base.max_cost_units * factor), 2),
        max_latency_ms=max(3000, int(round(base.max_latency_ms * factor))),
    )


def plan(
    est: ComplexityEstimate,
    req: QueryRequest,
    config: AppConfig,
) -> ExecutionPlan:
    """Convert a ComplexityEstimate into an ExecutionPlan DAG (Section 5.2)."""
    policy = config.policy
    rationale = list(est.rationale)

    # Determine start tier
    start_tier = est.predicted_tier
    if est.risk == "high":
        start_tier = "L"
        rationale.append("High-risk floor: mandatory start tier L.")
    elif est.needs_retrieval and start_tier == "S":
        start_tier = "M"
        rationale.append("KB-grounded request: elevated start tier to M for grounded synthesis.")
    elif est.needs_vision and req.image_b64 and start_tier == "S":
        start_tier = "M"
        rationale.append("Vision request: elevated start tier to M after vision extraction.")

    # Pre-generation parallel nodes
    nodes: list[PlanNode] = []
    pre_ids: list[str] = []

    if est.needs_retrieval and est.risk != "high":
        nodes.append(
            PlanNode(
                id="ret_1",
                type="retrieve",
                component=f"retriever:{config.retrieval.collection_name}",
            )
        )
        pre_ids.append("ret_1")
        rationale.append("Added parallel retrieve node (Zentara KB).")
    elif est.risk == "high" and config.retrieval.trusted_domain_collections:
        nodes.append(
            PlanNode(
                id="ret_1",
                type="retrieve",
                component=f"retriever:{config.retrieval.trusted_domain_collections[0]}",
            )
        )
        pre_ids.append("ret_1")

    if req.image_b64 is not None and policy.features.vision:
        nodes.append(
            PlanNode(
                id="vis_1",
                type="vision_extract",
                component="llm:VIS",
            )
        )
        pre_ids.append("vis_1")
        rationale.append("Added parallel vision_extract node.")

    if req.audio_b64 is not None and policy.features.asr:
        nodes.append(
            PlanNode(
                id="asr_1",
                type="transcribe",
                component="llm:ASR",
            )
        )
        pre_ids.append("asr_1")
        rationale.append("Added parallel transcribe node.")

    for idx, tool_name in enumerate(est.tools, start=1):
        tid = f"tool_{idx}"
        nodes.append(
            PlanNode(
                id=tid,
                type="tool_call",
                component=f"tool:{tool_name}",
                params={"tool": tool_name},
            )
        )
        pre_ids.append(tid)
        rationale.append(f"Added parallel tool_call node: {tool_name}.")

    # Generation node depends on all pre-generation nodes
    gen_id = "gen_1"
    nodes.append(
        PlanNode(
            id=gen_id,
            type="generate",
            component=f"llm:{start_tier}",
            params={"tier": start_tier},
            depends_on=pre_ids,
        )
    )

    # Verification decision (Section 5.2, AX)
    tier_score = est.estimated_correctness_score.get(start_tier, 0.5)
    tau_accept = policy.tau_accept.get(est.risk, 0.70)

    if est.risk == "high":
        verification_mode = "verify"
        rationale.append("High risk: mandatory independent-family cross-model verification.")
    elif est.risk == "medium":
        verification_mode = "verify"
        rationale.append("Medium risk: independent cross-model verification enabled.")
    elif tier_score < tau_accept + 0.05 or (start_tier in ("M", "L") and est.complexity >= 0.22):
        verification_mode = "verify"
        rationale.append(
            f"Verification enabled (tier={start_tier}, complexity={est.complexity:.2f}, "
            f"score={tier_score:.2f} vs tau_accept={tau_accept:.2f})."
        )
    else:
        verification_mode = "none"
        rationale.append(
            f"Low risk with high router estimate ({tier_score:.2f} >= {tau_accept:.2f}): "
            "verification=none (evidence_class=router_estimate_only)."
        )

    if verification_mode == "verify":
        nodes.append(
            PlanNode(
                id="ver_1",
                type="verify",
                component="llm:V",
                params={"verification_mode": "verify"},
                depends_on=[gen_id],
            )
        )
    elif "ret_1" in pre_ids:
        nodes.append(
            PlanNode(
                id="gnd_1",
                type="grounding_check",
                component="llm:V",
                params={"verification_mode": "grounding"},
                depends_on=["ret_1", gen_id],
            )
        )
        rationale.append(
            "Retrieval used: added grounding_check node (llm:V with lexical fallback) "
            "to verify answer claims against retrieved chunks."
        )

    # Escalation ladder starts after chosen start_tier
    if start_tier == "S":
        ladder = ["M", "L", "L+verify"]
    elif start_tier == "M":
        ladder = ["L", "L+verify"]
    else:
        ladder = ["L+verify"] if verification_mode == "none" else []

    base_budget = req.budget or policy.budget
    budget = _scale_budget(base_budget, est.complexity, est.risk)

    return ExecutionPlan(
        plan_id=f"plan_{uuid.uuid4().hex[:10]}",
        nodes=nodes,
        escalation_ladder=ladder,
        budget=budget,
        stop_policy=StopPolicy(
            epsilon=policy.epsilon,
            tau_accept=tau_accept,
            tau_abstain=policy.tau_abstain,
        ),
        rationale=rationale,
    )

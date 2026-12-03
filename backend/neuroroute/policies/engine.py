"""Policy Intelligence engine: isolated policy execution, diffing, gates, and recommendations."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.baselines.static_rules import run_static_rules
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import NeuroRouteError, PublicMode, QueryRequest, QueryResponse
from neuroroute.policies.schemas import (
    CategoryComparison,
    GateOutcomeStatus,
    GateResult,
    MetricDelta,
    MetricDirection,
    ParameterDiffItem,
    PolicyDefinitionDiff,
    PolicyEvaluationDetail,
    PolicyParameters,
    PolicyVersionRecord,
    PromotionGateConfig,
    RecommendationAction,
    RecommendationReport,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive
from neuroroute.storage.db import RunStore
from neuroroute.workloads.replay import (
    _execution_kind_for,
    _grade_workload_answer,
    _summarize_trace,
    aggregate_candidate_outcomes,
)
from neuroroute.workloads.schemas import (
    ReplayCandidateSummary,
    ReplayItemOutcome,
    WorkloadCollectionDetail,
)

PolicyExecutor = Callable[[QueryRequest, AppConfig, str], Awaitable[QueryResponse]]


def compute_policy_hash(params: PolicyParameters) -> str:
    """Deterministic SHA-256 hash over canonicalized PolicyParameters."""
    canonical = json.dumps(params.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def diff_policy_parameters(
    baseline: PolicyVersionRecord,
    candidate: PolicyVersionRecord,
) -> PolicyDefinitionDiff:
    """Compute flat parameter-by-parameter diff between two policy versions."""
    b_dict = baseline.parameters.model_dump(mode="json")
    c_dict = candidate.parameters.model_dump(mode="json")
    changes: list[ParameterDiffItem] = []

    def _walk(prefix: str, b_val: Any, c_val: Any) -> None:
        if isinstance(b_val, dict) and isinstance(c_val, dict):
            for key in sorted(set(b_val.keys()) | set(c_val.keys())):
                _walk(f"{prefix}.{key}" if prefix else key, b_val.get(key), c_val.get(key))
        elif b_val != c_val:
            changes.append(
                ParameterDiffItem(
                    parameter=prefix,
                    baseline_value=b_val,
                    candidate_value=c_val,
                )
            )

    _walk("", b_dict, c_dict)
    return PolicyDefinitionDiff(
        baseline_policy_id=baseline.policy_id,
        baseline_version=baseline.version,
        baseline_hash=baseline.content_sha256,
        candidate_policy_id=candidate.policy_id,
        candidate_version=candidate.version,
        candidate_hash=candidate.content_sha256,
        changed_count=len(changes),
        changes=changes,
    )


def apply_policy_to_config(base_config: AppConfig, params: PolicyParameters) -> AppConfig:
    """Return an isolated deep-copied AppConfig with ONLY supported routing policy parameters."""
    isolated = base_config.model_copy(deep=True)
    isolated.policy.tau_route = {
        "low": params.tau_route.low,
        "medium": params.tau_route.medium,
        "high": params.tau_route.high,
    }
    isolated.policy.tau_accept = {
        "low": params.tau_accept.low,
        "medium": params.tau_accept.medium,
        "high": params.tau_accept.high,
    }
    isolated.policy.tau_abstain = params.tau_abstain
    isolated.policy.epsilon = params.epsilon
    isolated.policy.tau_kb = params.tau_kb
    isolated.policy.self_consistency_k = params.self_consistency_k
    if params.max_cost_units is not None:
        isolated.policy.budget.max_cost_units = params.max_cost_units
    if params.max_latency_ms is not None:
        isolated.policy.budget.max_latency_ms = params.max_latency_ms
    isolated.policy.budget.max_escalations = params.max_escalations
    return isolated


def _pct_change(base: float | None, cand: float | None) -> float | None:
    if base is None or cand is None:
        return None
    if base == 0.0:
        return 0.0 if cand == 0.0 else None
    return round(((cand - base) / abs(base)) * 100.0, 2)


def _direction(
    diff: float | None,
    *,
    lower_is_better: bool | None,
    eps: float = 1e-6,
) -> MetricDirection:
    if diff is None:
        return "insufficient_evidence"
    if lower_is_better is None:
        return "neutral"
    if abs(diff) <= eps:
        return "neutral"
    if lower_is_better:
        return "beneficial" if diff < 0 else "harmful"
    return "beneficial" if diff > 0 else "harmful"


def compute_metric_deltas(
    baseline: ReplayCandidateSummary,
    candidate: ReplayCandidateSummary,
) -> list[MetricDelta]:
    """Compute structured baseline vs candidate metric deltas with explicit directionality."""
    b_total = baseline.total_workloads
    c_total = candidate.total_workloads
    b_succ_rate = round(baseline.succeeded / b_total, 4) if b_total > 0 else None
    c_succ_rate = round(candidate.succeeded / c_total, 4) if c_total > 0 else None
    b_fail_rate = round(baseline.failed / b_total, 4) if b_total > 0 else None
    c_fail_rate = round(candidate.failed / c_total, 4) if c_total > 0 else None
    b_abs_rate = (
        round(baseline.abstention_count / baseline.succeeded, 4) if baseline.succeeded > 0 else None
    )
    c_abs_rate = (
        round(candidate.abstention_count / candidate.succeeded, 4)
        if candidate.succeeded > 0
        else None
    )

    def _mk(
        metric: str,
        unit: str,
        b: float | None,
        c: float | None,
        *,
        lower_is_better: bool | None,
        note: str = "",
    ) -> MetricDelta:
        has_both = b is not None and c is not None
        diff = round(c - b, 6) if has_both else None
        return MetricDelta(
            metric=metric,
            unit=unit,
            baseline_value=b,
            candidate_value=c,
            absolute_diff=diff,
            relative_pct_change=_pct_change(b, c) if has_both else None,
            direction=_direction(diff, lower_is_better=lower_is_better),
            sufficient_evidence=has_both,
            note=note,
        )

    return [
        _mk("success_rate", "ratio", b_succ_rate, c_succ_rate, lower_is_better=False),
        _mk("failure_rate", "ratio", b_fail_rate, c_fail_rate, lower_is_better=True),
        _mk(
            "mean_latency_ms",
            "ms (sim)" if baseline.execution_kind == "simulated_mock" else "ms",
            baseline.mean_latency_ms,
            candidate.mean_latency_ms,
            lower_is_better=True,
        ),
        _mk(
            "median_latency_ms",
            "ms (sim)" if baseline.execution_kind == "simulated_mock" else "ms",
            baseline.median_latency_ms,
            candidate.median_latency_ms,
            lower_is_better=True,
        ),
        _mk(
            "total_relative_cost_units",
            "RCU",
            baseline.total_relative_cost_units,
            candidate.total_relative_cost_units,
            lower_is_better=True,
            note="Relative cost units (not USD).",
        ),
        _mk(
            "total_tokens_in",
            "tokens",
            float(baseline.total_tokens_in),
            float(candidate.total_tokens_in),
            lower_is_better=True,
        ),
        _mk(
            "total_tokens_out",
            "tokens",
            float(baseline.total_tokens_out),
            float(candidate.total_tokens_out),
            lower_is_better=None,
        ),
        _mk(
            "abstention_rate",
            "ratio",
            b_abs_rate,
            c_abs_rate,
            lower_is_better=None,
            note="Context-dependent: safety abstentions are not automatically failures.",
        ),
        _mk(
            "escalation_count",
            "count",
            float(baseline.escalation_count),
            float(candidate.escalation_count),
            lower_is_better=None,
        ),
        _mk(
            "fallback_count",
            "count",
            float(baseline.fallback_count),
            float(candidate.fallback_count),
            lower_is_better=True,
        ),
        _mk(
            "grader_pass_rate",
            "ratio",
            baseline.pass_rate,
            candidate.pass_rate,
            lower_is_better=False,
            note=(
                f"Graded workloads: baseline={baseline.graded_count}, "
                f"candidate={candidate.graded_count}."
                if baseline.graded_count > 0 or candidate.graded_count > 0
                else "Unavailable: no deterministic graders configured on this collection."
            ),
        ),
    ]


def compute_category_comparisons(
    baseline_outcomes: list[ReplayItemOutcome],
    candidate_outcomes: list[ReplayItemOutcome],
) -> list[CategoryComparison]:
    """Compare baseline vs candidate per workload category."""
    cats = sorted(
        {o.category for o in baseline_outcomes} | {o.category for o in candidate_outcomes}
    )
    out: list[CategoryComparison] = []
    for cat in cats:
        b_items = [o for o in baseline_outcomes if o.category == cat]
        c_items = [o for o in candidate_outcomes if o.category == cat]
        n = max(len(b_items), len(c_items))
        b_succ = sum(1 for o in b_items if o.status == "completed")
        c_succ = sum(1 for o in c_items if o.status == "completed")
        b_fail = sum(1 for o in b_items if o.status == "failed")
        c_fail = sum(1 for o in c_items if o.status == "failed")
        b_sr = round(b_succ / len(b_items), 4) if b_items else 0.0
        c_sr = round(c_succ / len(c_items), 4) if c_items else 0.0
        b_fr = round(b_fail / len(b_items), 4) if b_items else 0.0
        c_fr = round(c_fail / len(c_items), 4) if c_items else 0.0

        b_costs = [o.relative_cost_units for o in b_items if o.relative_cost_units is not None]
        c_costs = [o.relative_cost_units for o in c_items if o.relative_cost_units is not None]
        b_mc = round(sum(b_costs) / len(b_costs), 6) if b_costs else None
        c_mc = round(sum(c_costs) / len(c_costs), 6) if c_costs else None

        b_graded = [o for o in b_items if o.grade is not None]
        c_graded = [o for o in c_items if o.grade is not None]
        b_pr = (
            round(sum(1 for o in b_graded if o.grade and o.grade.passed) / len(b_graded), 4)
            if b_graded
            else None
        )
        c_pr = (
            round(sum(1 for o in c_graded if o.grade and o.grade.passed) / len(c_graded), 4)
            if c_graded
            else None
        )

        status: Literal["improved", "regressed", "unchanged", "insufficient_evidence"]
        if len(b_items) == 0 or len(c_items) == 0:
            status = "insufficient_evidence"
        elif c_fr > b_fr or (b_pr is not None and c_pr is not None and c_pr < b_pr):
            status = "regressed"
        elif (
            c_fr < b_fr
            or (b_pr is not None and c_pr is not None and c_pr > b_pr)
            or (b_mc is not None and c_mc is not None and c_mc < b_mc - 1e-6)
        ):
            status = "improved"
        else:
            status = "unchanged"

        out.append(
            CategoryComparison(
                category=cat,
                workload_count=n,
                baseline_success_rate=b_sr,
                candidate_success_rate=c_sr,
                baseline_failure_rate=b_fr,
                candidate_failure_rate=c_fr,
                baseline_mean_cost=b_mc,
                candidate_mean_cost=c_mc,
                baseline_pass_rate=b_pr,
                candidate_pass_rate=c_pr,
                status=status,
            )
        )
    return out


def evaluate_promotion_gates(
    gate_cfg: PromotionGateConfig,
    baseline: ReplayCandidateSummary,
    candidate: ReplayCandidateSummary,
    category_comparisons: list[CategoryComparison],
) -> tuple[GateOutcomeStatus, list[GateResult]]:
    """Evaluate all configured promotion gates into PASS, FAIL, INSUFFICIENT_DATA, or BLOCKED."""
    results: list[GateResult] = []
    n_workloads = min(baseline.total_workloads, candidate.total_workloads)

    # Distinguish empty cohort (INSUFFICIENT_DATA) from actual execution failure (BLOCKED)
    if candidate.total_workloads > 0 and candidate.succeeded == 0 and candidate.failed > 0:
        results.append(
            GateResult(
                gate_name="execution_completeness",
                threshold=">= 1 completed candidate workload",
                baseline_value=f"{baseline.succeeded}/{baseline.total_workloads}",
                candidate_value=f"{candidate.succeeded}/{candidate.total_workloads}",
                actual_delta="blocked",
                status="BLOCKED",
                reason="Candidate evaluation failed to complete any workloads.",
            )
        )
        return "BLOCKED", results

    if n_workloads == 0:
        results.append(
            GateResult(
                gate_name="min_evaluated_workloads",
                threshold=f">= {gate_cfg.min_evaluated_workloads}",
                baseline_value=str(baseline.total_workloads),
                candidate_value=str(candidate.total_workloads),
                actual_delta=str(-gate_cfg.min_evaluated_workloads),
                status="INSUFFICIENT_DATA",
                reason=(
                    "Empty cohort assigned (baseline="
                    f"{baseline.total_workloads}, candidate={candidate.total_workloads}); "
                    "cannot compare cohorts."
                ),
            )
        )
        return "INSUFFICIENT_DATA", results

    # 1. Minimum evaluated workload count
    if n_workloads < gate_cfg.min_evaluated_workloads:
        results.append(
            GateResult(
                gate_name="min_evaluated_workloads",
                threshold=f">= {gate_cfg.min_evaluated_workloads}",
                baseline_value=str(baseline.total_workloads),
                candidate_value=str(candidate.total_workloads),
                actual_delta=str(n_workloads - gate_cfg.min_evaluated_workloads),
                status="INSUFFICIENT_DATA",
                reason=(
                    f"Only {n_workloads} workload(s) evaluated; gate requires at least "
                    f"{gate_cfg.min_evaluated_workloads}."
                ),
            )
        )
    else:
        results.append(
            GateResult(
                gate_name="min_evaluated_workloads",
                threshold=f">= {gate_cfg.min_evaluated_workloads}",
                baseline_value=str(baseline.total_workloads),
                candidate_value=str(candidate.total_workloads),
                actual_delta="0",
                status="PASS",
                reason=f"Evaluated {n_workloads} workloads (meets minimum).",
            )
        )

    # 2. Failure-rate increase gate
    b_fr = baseline.failed / baseline.total_workloads
    c_fr = candidate.failed / candidate.total_workloads
    fr_delta = round(c_fr - b_fr, 4)
    fr_status: GateOutcomeStatus = (
        "PASS" if fr_delta <= gate_cfg.max_failure_rate_increase else "FAIL"
    )
    results.append(
        GateResult(
            gate_name="max_failure_rate_increase",
            threshold=f"<= +{gate_cfg.max_failure_rate_increase:.2%}",
            baseline_value=f"{b_fr:.2%}",
            candidate_value=f"{c_fr:.2%}",
            actual_delta=f"{fr_delta:+.2%}",
            status=fr_status,
            reason=(
                "Failure rate within allowed bound."
                if fr_status == "PASS"
                else f"Failure rate increased by {fr_delta:+.2%}, exceeding threshold."
            ),
        )
    )

    # 3. Latency increase gate
    lat_pct = _pct_change(baseline.mean_latency_ms, candidate.mean_latency_ms)
    if lat_pct is None:
        results.append(
            GateResult(
                gate_name="max_latency_increase_pct",
                threshold=f"<= +{gate_cfg.max_latency_increase_pct:.1f}%",
                baseline_value=str(baseline.mean_latency_ms),
                candidate_value=str(candidate.mean_latency_ms),
                actual_delta="unavailable",
                status="INSUFFICIENT_DATA",
                reason="Latency measurement unavailable for baseline or candidate.",
            )
        )
    else:
        lat_status: GateOutcomeStatus = (
            "PASS" if lat_pct <= gate_cfg.max_latency_increase_pct else "FAIL"
        )
        results.append(
            GateResult(
                gate_name="max_latency_increase_pct",
                threshold=f"<= +{gate_cfg.max_latency_increase_pct:.1f}%",
                baseline_value=f"{baseline.mean_latency_ms:.2f} ms",
                candidate_value=f"{candidate.mean_latency_ms:.2f} ms",
                actual_delta=f"{lat_pct:+.1f}%",
                status=lat_status,
                reason=(
                    "Mean latency change within allowed bound."
                    if lat_status == "PASS"
                    else f"Mean latency increased by {lat_pct:+.1f}%."
                ),
            )
        )

    # 4. Relative cost increase gate (use per-workload mean RCU when cohort sizes differ)
    use_mean_cost = baseline.total_workloads != candidate.total_workloads
    b_cost_val = (
        baseline.mean_relative_cost_units if use_mean_cost else baseline.total_relative_cost_units
    )
    c_cost_val = (
        candidate.mean_relative_cost_units
        if use_mean_cost
        else candidate.total_relative_cost_units
    )
    cost_pct = _pct_change(b_cost_val, c_cost_val)
    if cost_pct is None or b_cost_val is None or c_cost_val is None:
        results.append(
            GateResult(
                gate_name="max_relative_cost_increase_pct",
                threshold=f"<= +{gate_cfg.max_relative_cost_increase_pct:.1f}%",
                baseline_value=str(b_cost_val),
                candidate_value=str(c_cost_val),
                actual_delta="unavailable",
                status="INSUFFICIENT_DATA",
                reason="Relative cost units unavailable.",
            )
        )
    else:
        cost_status: GateOutcomeStatus = (
            "PASS" if cost_pct <= gate_cfg.max_relative_cost_increase_pct else "FAIL"
        )
        unit_lbl = "RCU/workload" if use_mean_cost else "RCU"
        results.append(
            GateResult(
                gate_name="max_relative_cost_increase_pct",
                threshold=f"<= +{gate_cfg.max_relative_cost_increase_pct:.1f}%",
                baseline_value=f"{b_cost_val:.4f} {unit_lbl}",
                candidate_value=f"{c_cost_val:.4f} {unit_lbl}",
                actual_delta=f"{cost_pct:+.1f}%",
                status=cost_status,
                reason=(
                    f"Relative cost ({unit_lbl}) within allowed bound."
                    if cost_status == "PASS"
                    else f"Relative cost ({unit_lbl}) increased by {cost_pct:+.1f}%."
                ),
            )
        )

    # 5. Abstention-rate increase gate (with safety caveat)
    b_abs = baseline.abstention_count / baseline.succeeded if baseline.succeeded > 0 else 0.0
    c_abs = candidate.abstention_count / candidate.succeeded if candidate.succeeded > 0 else 0.0
    abs_delta = round(c_abs - b_abs, 4)
    abs_status: GateOutcomeStatus = (
        "PASS" if abs_delta <= gate_cfg.max_abstention_rate_increase else "FAIL"
    )
    results.append(
        GateResult(
            gate_name="max_abstention_rate_increase",
            threshold=f"<= +{gate_cfg.max_abstention_rate_increase:.2%}",
            baseline_value=f"{b_abs:.2%}",
            candidate_value=f"{c_abs:.2%}",
            actual_delta=f"{abs_delta:+.2%}",
            status=abs_status,
            reason=(
                "Abstention rate within threshold (review safety abstentions separately)."
                if abs_status == "PASS"
                else (
                    f"Abstention rate rose by {abs_delta:+.2%}; verify whether additional "
                    "abstentions are safety-justified."
                )
            ),
        )
    )

    # 6. Grader quality gate (never passes with missing/ungraded workloads when required)
    n_graded = min(baseline.graded_count, candidate.graded_count)
    if gate_cfg.require_graded_quality_gate or n_graded >= gate_cfg.min_graded_workloads:
        if (
            n_graded < gate_cfg.min_graded_workloads
            or baseline.pass_rate is None
            or candidate.pass_rate is None
        ):
            results.append(
                GateResult(
                    gate_name="grader_pass_rate_delta",
                    threshold=(
                        f">= {gate_cfg.min_grader_pass_rate_delta:+.2%} "
                        f"(min {gate_cfg.min_graded_workloads} graded)"
                    ),
                    baseline_value=f"{baseline.pass_rate:.2%}"
                    if baseline.pass_rate is not None
                    else "Unavailable",
                    candidate_value=f"{candidate.pass_rate:.2%}"
                    if candidate.pass_rate is not None
                    else "Unavailable",
                    actual_delta="unavailable",
                    status="INSUFFICIENT_DATA",
                    reason=(
                        f"Only {n_graded} graded workload(s); quality gate requires at least "
                        f"{gate_cfg.min_graded_workloads} deterministically graded workloads."
                    ),
                )
            )
        else:
            pr_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
            pr_status: GateOutcomeStatus = (
                "PASS" if pr_delta >= gate_cfg.min_grader_pass_rate_delta else "FAIL"
            )
            results.append(
                GateResult(
                    gate_name="grader_pass_rate_delta",
                    threshold=f">= {gate_cfg.min_grader_pass_rate_delta:+.2%}",
                    baseline_value=f"{baseline.pass_rate:.2%}",
                    candidate_value=f"{candidate.pass_rate:.2%}",
                    actual_delta=f"{pr_delta:+.2%}",
                    status=pr_status,
                    reason=(
                        "Deterministic grader pass rate meets threshold."
                        if pr_status == "PASS"
                        else f"Grader pass rate regressed by {pr_delta:+.2%}."
                    ),
                )
            )

    # 7. Per-category max failure regression gates
    for cat_name, max_inc in gate_cfg.category_max_failure_increase.items():
        match = next((c for c in category_comparisons if c.category == cat_name), None)
        if match is None:
            results.append(
                GateResult(
                    gate_name=f"category_failure_{cat_name}",
                    threshold=f"<= +{max_inc:.2%}",
                    baseline_value="Unavailable",
                    candidate_value="Unavailable",
                    actual_delta="unavailable",
                    status="INSUFFICIENT_DATA",
                    reason=f"Category '{cat_name}' not present in evaluated workload collection.",
                )
            )
        else:
            cat_delta = round(match.candidate_failure_rate - match.baseline_failure_rate, 4)
            cat_st: GateOutcomeStatus = "PASS" if cat_delta <= max_inc else "FAIL"
            results.append(
                GateResult(
                    gate_name=f"category_failure_{cat_name}",
                    threshold=f"<= +{max_inc:.2%}",
                    baseline_value=f"{match.baseline_failure_rate:.2%}",
                    candidate_value=f"{match.candidate_failure_rate:.2%}",
                    actual_delta=f"{cat_delta:+.2%}",
                    status=cat_st,
                    reason=(
                        f"Category '{cat_name}' failure delta within threshold."
                        if cat_st == "PASS"
                        else f"Category '{cat_name}' failure rate increased by {cat_delta:+.2%}."
                    ),
                )
            )

    statuses = {r.status for r in results}
    if "BLOCKED" in statuses:
        return "BLOCKED", results
    if "FAIL" in statuses:
        return "FAIL", results
    if "INSUFFICIENT_DATA" in statuses:
        return "INSUFFICIENT_DATA", results
    return "PASS", results


def build_recommendation_report(
    *,
    overall_status: GateOutcomeStatus,
    execution_kind: Literal["simulated_mock", "live_provider"],
    policy_diff: PolicyDefinitionDiff,
    metric_deltas: list[MetricDelta],
    category_comparisons: list[CategoryComparison],
    gate_results: list[GateResult],
) -> RecommendationReport:
    """Generate a deterministic, evidence-backed promotion recommendation report."""
    improvements = [
        f"{m.metric}: {m.baseline_value} -> {m.candidate_value} ({m.relative_pct_change:+.1f}%)"
        if m.relative_pct_change is not None
        else f"{m.metric}: {m.baseline_value} -> {m.candidate_value}"
        for m in metric_deltas
        if m.direction == "beneficial"
    ]
    regressions = [
        f"{m.metric}: {m.baseline_value} -> {m.candidate_value} ({m.relative_pct_change:+.1f}%)"
        if m.relative_pct_change is not None
        else f"{m.metric}: {m.baseline_value} -> {m.candidate_value}"
        for m in metric_deltas
        if m.direction == "harmful"
    ]
    benefited = [c.category for c in category_comparisons if c.status == "improved"]
    regressed = [c.category for c in category_comparisons if c.status == "regressed"]

    unknowns: list[str] = []
    if execution_kind == "simulated_mock":
        unknowns.append(
            "Executed offline with simulated mock provider; results do NOT prove production "
            "quality, real-world latency, or actual USD cost savings."
        )
    for m in metric_deltas:
        if not m.sufficient_evidence:
            unknowns.append(f"{m.metric}: {m.note or 'insufficient evidence'}")

    action_map: dict[GateOutcomeStatus, RecommendationAction] = {
        "PASS": "RECOMMEND_CONTROLLED_ROLLOUT",
        "FAIL": "DO_NOT_PROMOTE",
        "INSUFFICIENT_DATA": "COLLECT_MORE_EVIDENCE",
        "BLOCKED": "EVALUATION_BLOCKED",
    }
    recommendation = action_map[overall_status]

    if recommendation == "RECOMMEND_CONTROLLED_ROLLOUT":
        next_action = (
            "All configured offline gates passed. Controlled rollout requires further "
            "real-environment validation before production promotion."
            if execution_kind == "simulated_mock"
            else "All configured promotion gates passed. Proceed with staged canary rollout."
        )
    elif recommendation == "DO_NOT_PROMOTE":
        failed_names = ", ".join(r.gate_name for r in gate_results if r.status == "FAIL")
        next_action = f"Do not promote. Address failed gate(s): {failed_names}."
    elif recommendation == "COLLECT_MORE_EVIDENCE":
        insuff_names = ", ".join(
            r.gate_name for r in gate_results if r.status == "INSUFFICIENT_DATA"
        )
        next_action = f"Collect more workload/grader evidence for: {insuff_names}."
    else:
        next_action = "Resolve blocking execution failures before re-evaluating."

    summary = (
        f"Compared candidate policy v{policy_diff.candidate_version} against baseline "
        f"v{policy_diff.baseline_version} ({policy_diff.changed_count} parameter change(s)). "
        f"Overall gate status: {overall_status}."
    )

    return RecommendationReport(
        recommendation=recommendation,
        overall_gate_status=overall_status,
        execution_kind=execution_kind,
        summary=summary,
        policy_changes=policy_diff.changes,
        improvements=improvements,
        regressions=regressions,
        benefited_categories=benefited,
        regressed_categories=regressed,
        unknowns_and_caveats=unknowns,
        next_action=next_action,
    )


class PolicyEvaluationService:
    """Executes side-by-side baseline vs candidate policy evaluations with full isolation."""

    def __init__(
        self,
        config: AppConfig,
        registry: ProviderRegistry,
        retriever: HybridRetriever,
        store: RunStore,
        *,
        executor_override: PolicyExecutor | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.retriever = retriever
        self.store = store
        self._executor_override = executor_override

    async def _execute_with_config(
        self,
        req: QueryRequest,
        eff_cfg: AppConfig,
        cache_namespace: str,
    ) -> QueryResponse:
        if self._executor_override is not None:
            return await self._executor_override(req, eff_cfg, cache_namespace)
        if req.mode == "adaptive":
            return await run_adaptive(
                req,
                eff_cfg,
                self.registry,
                self.retriever,
                store=None,
                cache_namespace=cache_namespace,
            )
        if req.mode == "static_rules":
            return await run_static_rules(
                req,
                eff_cfg,
                self.registry,
                self.retriever,
                store=None,
                cache_namespace=cache_namespace,
            )
        return await run_fixed_pipeline(
            req,
            eff_cfg,
            self.registry,
            self.retriever,
            store=None,
            cache_namespace=cache_namespace,
        )

    async def _run_policy_pass(
        self,
        collection: WorkloadCollectionDetail,
        policy_ver: PolicyVersionRecord,
        routing_strategy: PublicMode,
        cache_namespace: str,
    ) -> tuple[ReplayCandidateSummary, list[ReplayItemOutcome]]:
        eff_cfg = apply_policy_to_config(self.config, policy_ver.parameters)
        exec_kind = _execution_kind_for(eff_cfg.provider_mode)
        outcomes: list[ReplayItemOutcome] = []

        for record in collection.records:
            query_text = record.primary_query()
            msg_count = len(record.messages)
            fidelity: Literal["single_turn", "flattened_role_prefixed_multi_turn"] = (
                "single_turn"
                if msg_count == 1 and record.messages[0].role == "user"
                else "flattened_role_prefixed_multi_turn"
            )
            req = QueryRequest(query=query_text, mode=routing_strategy)
            try:
                resp = await self._execute_with_config(req, eff_cfg, cache_namespace)
                (
                    resolved_tiers,
                    resolved_models,
                    tokens_in,
                    tokens_out,
                    fallback_occurred,
                    trace_summary,
                ) = _summarize_trace(resp)
                grade = _grade_workload_answer(record, resp.answer)
                raw_cn = getattr(resp.totals, "cache_neutral_latency_ms", None)
                outcomes.append(
                    ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=routing_strategy,
                        status="completed",
                        provider_mode=resp.provider_mode,
                        execution_kind=_execution_kind_for(resp.provider_mode),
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
                )
            except NeuroRouteError as exc:
                outcomes.append(
                    ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=routing_strategy,
                        status="failed",
                        provider_mode=eff_cfg.provider_mode,
                        execution_kind=exec_kind,
                        message_count=msg_count,
                        input_fidelity=fidelity,
                        error_code=exc.code.value,
                        error_message=exc.message,
                    )
                )
            except Exception as exc:
                outcomes.append(
                    ReplayItemOutcome(
                        workload_id=record.workload_id,
                        category=record.category,
                        candidate_mode=routing_strategy,
                        status="failed",
                        provider_mode=eff_cfg.provider_mode,
                        execution_kind=exec_kind,
                        message_count=msg_count,
                        input_fidelity=fidelity,
                        error_code="policy_evaluation_error",
                        error_message=str(exc) or type(exc).__name__,
                    )
                )

        summary = aggregate_candidate_outcomes(routing_strategy, outcomes, exec_kind)
        return summary, outcomes

    async def evaluate(
        self,
        *,
        collection: WorkloadCollectionDetail,
        baseline: PolicyVersionRecord,
        candidate: PolicyVersionRecord,
        routing_strategy: PublicMode,
        gate_config: PromotionGateConfig,
    ) -> PolicyEvaluationDetail:
        """Execute baseline & candidate on identical workloads, diff, gate, and persist."""
        eval_id = f"peval_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(UTC).isoformat()
        exec_kind = _execution_kind_for(self.config.provider_mode)

        base_ns = f"{eval_id}:baseline:{baseline.content_sha256[:8]}"
        cand_ns = f"{eval_id}:candidate:{candidate.content_sha256[:8]}"

        baseline_summary, baseline_outcomes = await self._run_policy_pass(
            collection, baseline, routing_strategy, base_ns
        )
        candidate_summary, candidate_outcomes = await self._run_policy_pass(
            collection, candidate, routing_strategy, cand_ns
        )

        policy_diff = diff_policy_parameters(baseline, candidate)
        metric_deltas = compute_metric_deltas(baseline_summary, candidate_summary)
        category_comparisons = compute_category_comparisons(baseline_outcomes, candidate_outcomes)
        overall_gate_status, gate_results = evaluate_promotion_gates(
            gate_config, baseline_summary, candidate_summary, category_comparisons
        )
        report = build_recommendation_report(
            overall_status=overall_gate_status,
            execution_kind=exec_kind,
            policy_diff=policy_diff,
            metric_deltas=metric_deltas,
            category_comparisons=category_comparisons,
            gate_results=gate_results,
        )

        detail = PolicyEvaluationDetail(
            evaluation_id=eval_id,
            collection_id=collection.collection_id,
            collection_name=collection.name,
            collection_hash=collection.content_sha256,
            routing_strategy=routing_strategy,
            baseline_policy_id=baseline.policy_id,
            baseline_version=baseline.version,
            baseline_hash=baseline.content_sha256,
            candidate_policy_id=candidate.policy_id,
            candidate_version=candidate.version,
            candidate_hash=candidate.content_sha256,
            provider_mode=self.config.provider_mode,
            execution_kind=exec_kind,
            workload_count=len(collection.records),
            overall_gate_status=overall_gate_status,
            recommendation=report.recommendation,
            created_at=created_at,
            gate_config=gate_config,
            policy_diff=policy_diff,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            metric_deltas=metric_deltas,
            category_comparisons=category_comparisons,
            gate_results=gate_results,
            recommendation_report=report,
            baseline_outcomes=baseline_outcomes,
            candidate_outcomes=candidate_outcomes,
            reproducibility={
                "evaluation_id": eval_id,
                "execution_order": ["baseline", "candidate"],
                "cache_namespaces": {"baseline": base_ns, "candidate": cand_ns},
                "collection_hash": collection.content_sha256,
                "baseline_hash": baseline.content_sha256,
                "candidate_hash": candidate.content_sha256,
                "routing_strategy": routing_strategy,
                "provider_mode": self.config.provider_mode,
                "execution_kind": exec_kind,
            },
        )
        self.store.save_policy_evaluation(detail.model_dump(mode="json"))
        # Mark evaluated candidate version as immutable 'evaluated' if it was a draft
        if candidate.status == "draft":
            self.store.mark_policy_version_evaluated(candidate.policy_id, candidate.version)
        return detail

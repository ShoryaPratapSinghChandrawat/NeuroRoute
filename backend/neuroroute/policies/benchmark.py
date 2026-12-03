"""Cross-Evaluation Policy Benchmark & Evidence Explorer (Sprint 8 / 8.1).

Compares multiple evaluated policy candidates pinned to the exact same workload
collection, baseline policy version/hash, and routing strategy using NeuroRoute's
actual persisted `PolicyEvaluationDetail`, `ReplayCandidateSummary`,
`ReplayItemOutcome`, and `CategoryComparison` records.

IMPORTANT:
- Strictly offline (`execution_kind == "simulated_mock"`, `provider_mode == "mock"`).
- Deterministic Pareto-dominance analysis with NO arbitrary weighted composite scores.
- Missing measurements remain unavailable (`None` / `INSUFFICIENT_EVIDENCE`), never 0.
- Analytical benchmark results are independent of source evaluation gates and NEVER
  authorize rollout creation or enable live/paid provider dispatch.
"""

from __future__ import annotations

import statistics
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroroute.storage.db import RunStore

ParetoStatus = Literal["pareto_frontier", "dominated", "non_comparable"]
CategoryStatus = Literal[
    "improved",
    "regressed",
    "mixed",
    "neutral",
    "insufficient_evidence",
    "absent_on_one_side",
]

PARETO_METRIC_DIRECTIONS: dict[str, Literal["maximize", "minimize"]] = {
    "success_rate": "maximize",
    "grader_pass_rate": "maximize",
    "mean_latency_ms": "minimize",
    "mean_relative_cost_units": "minimize",
    "failure_rate": "minimize",
}


class PolicyBenchmarkCreateRequest(BaseModel):
    """Request to create an immutable cross-evaluation policy benchmark report."""

    model_config = ConfigDict(extra="forbid")

    evaluation_ids: list[str] = Field(..., min_length=2, max_length=25)
    min_category_samples: int = Field(default=2, ge=1, le=50)
    actor: str = Field(default="local-operator", min_length=1, max_length=120)

    @model_validator(mode="after")
    def _no_duplicate_ids(self) -> PolicyBenchmarkCreateRequest:
        if len(set(self.evaluation_ids)) != len(self.evaluation_ids):
            raise ValueError("Duplicate evaluation_ids are not permitted in a benchmark suite.")
        return self


class CandidateBenchmarkMetrics(BaseModel):
    """Measured candidate metrics pinned to a single immutable evaluation."""

    evaluation_id: str
    candidate_policy_id: str
    candidate_version: int
    candidate_hash: str
    sample_count: int
    graded_workload_count: int
    success_rate: float | None = None
    failure_rate: float | None = None
    mean_latency_ms: float | None = None
    median_latency_ms: float | None = None
    mean_relative_cost_units: float | None = None
    total_relative_cost_units: float | None = None
    abstention_rate: float | None = None
    escalation_rate: float | None = None
    fallback_rate: float | None = None
    grader_pass_rate: float | None = None
    source_gate_status: str
    promotion_eligible: bool
    pareto_status: ParetoStatus = "non_comparable"
    dominated_by: list[str] = Field(default_factory=list)
    missing_evidence_reasons: list[str] = Field(default_factory=list)


class CategoryCandidateComparison(BaseModel):
    """Category-level comparison for one candidate against the shared baseline."""

    evaluation_id: str
    candidate_policy_id: str
    candidate_version: int
    workload_count: int
    baseline_success_rate: float | None = None
    baseline_failure_rate: float | None = None
    candidate_success_rate: float | None = None
    candidate_failure_rate: float | None = None
    baseline_mean_cost_units: float | None = None
    candidate_mean_cost_units: float | None = None
    baseline_grader_pass_rate: float | None = None
    candidate_grader_pass_rate: float | None = None
    status: CategoryStatus
    reason: str


class CategoryBenchmarkSummary(BaseModel):
    """Category-level intelligence across all benchmarked candidates."""

    category: str
    min_category_samples: int
    comparisons: list[CategoryCandidateComparison]
    has_regression: bool = False
    has_insufficient_evidence: bool = False


class ParetoAnalysisSummary(BaseModel):
    """Deterministic Pareto-dominance summary without weighted composite scores."""

    metric_directions: dict[str, str] = Field(
        default_factory=lambda: dict(PARETO_METRIC_DIRECTIONS)
    )
    frontier_evaluation_ids: list[str] = Field(default_factory=list)
    dominated_evaluation_ids: list[str] = Field(default_factory=list)
    non_comparable_evaluation_ids: list[str] = Field(default_factory=list)
    note: str = (
        "Analytical comparison only; Pareto position does not authorize rollout creation "
        "and is independent of source evaluation gates."
    )


class PolicyBenchmarkReportRecord(BaseModel):
    """Immutable persisted cross-evaluation policy benchmark report."""

    report_id: str
    source_evaluation_ids: list[str]
    collection_id: str
    collection_hash: str
    baseline_policy_id: str
    baseline_version: int
    baseline_hash: str
    routing_strategy: str
    min_category_samples: int
    calculation_version: str = "sprint8_1_benchmark_v2"
    candidates: list[CandidateBenchmarkMetrics]
    categories: list[CategoryBenchmarkSummary]
    pareto: ParetoAnalysisSummary
    execution_kind: Literal["simulated_mock"] = "simulated_mock"
    created_at: str


def _extract_candidate_metrics(ev: dict[str, Any]) -> CandidateBenchmarkMetrics:
    """Extract sample-count-aware candidate metrics from real PolicyEvaluationDetail.

    Uses `candidate_outcomes` (`ReplayItemOutcome[]`) when present, and real
    `candidate_summary` (`ReplayCandidateSummary`) fields otherwise. Never coerces
    missing measurements to zero.
    """
    cand_summary = ev.get("candidate_summary") or {}
    outcomes = ev.get("candidate_outcomes") or []
    sample_count = int(cand_summary.get("total_workloads", len(outcomes)))
    graded_count = int(cand_summary.get("graded_count", 0))
    missing: list[str] = []

    if sample_count <= 0:
        missing.append("zero_evaluated_workloads")
        return CandidateBenchmarkMetrics(
            evaluation_id=ev["evaluation_id"],
            candidate_policy_id=ev["candidate_policy_id"],
            candidate_version=int(ev["candidate_version"]),
            candidate_hash=ev["candidate_hash"],
            sample_count=0,
            graded_workload_count=0,
            source_gate_status=str(ev.get("overall_gate_status", "UNKNOWN")),
            promotion_eligible=str(ev.get("overall_gate_status", "")) == "PASS",
            missing_evidence_reasons=missing,
        )

    if outcomes:
        n = len(outcomes)
        sample_count = n
        succ = sum(1 for o in outcomes if o.get("status") == "completed")
        fail = sum(1 for o in outcomes if o.get("status") == "failed")
        success_rate: float | None = round(succ / n, 6)
        failure_rate: float | None = round(fail / n, 6)

        lats = [float(o["latency_ms"]) for o in outcomes if o.get("latency_ms") is not None]
        mean_lat = round(sum(lats) / len(lats), 6) if len(lats) == n else None
        med_lat = round(statistics.median(lats), 6) if len(lats) == n else None

        costs = [
            float(o["relative_cost_units"])
            for o in outcomes
            if o.get("relative_cost_units") is not None
        ]
        mean_cost = round(sum(costs) / len(costs), 6) if len(costs) == n else None
        total_cost = round(sum(costs), 6) if len(costs) == n else None

        # Denominator for abstention, escalation, and fallback rates is total_workloads (n)
        abst = sum(1 for o in outcomes if o.get("abstained") is True)
        esc = sum(1 for o in outcomes if int(o.get("escalation_count") or 0) > 0)
        fb = sum(1 for o in outcomes if o.get("fallback_occurred") is True)
        abst_rate: float | None = round(abst / n, 6)
        esc_rate: float | None = round(esc / n, 6)
        fb_rate: float | None = round(fb / n, 6)

        graded = [
            o["grade"]["passed"]
            for o in outcomes
            if isinstance(o.get("grade"), dict) and o["grade"].get("passed") is not None
        ]
        graded_count = len(graded)
        grader_rate = (
            round(sum(1 for p in graded if p is True) / graded_count, 6)
            if graded_count > 0
            else None
        )
    else:
        succeeded = cand_summary.get("succeeded")
        failed = cand_summary.get("failed")
        success_rate = (
            round(int(succeeded) / sample_count, 6) if succeeded is not None else None
        )
        failure_rate = (
            round(int(failed) / sample_count, 6) if failed is not None else None
        )
        mean_lat = (
            float(cand_summary["mean_latency_ms"])
            if cand_summary.get("mean_latency_ms") is not None
            else None
        )
        med_lat = (
            float(cand_summary["median_latency_ms"])
            if cand_summary.get("median_latency_ms") is not None
            else None
        )
        mean_cost = (
            float(cand_summary["mean_relative_cost_units"])
            if cand_summary.get("mean_relative_cost_units") is not None
            else None
        )
        total_cost = (
            float(cand_summary["total_relative_cost_units"])
            if cand_summary.get("total_relative_cost_units") is not None
            else None
        )
        abst_cnt = cand_summary.get("abstention_count")
        esc_cnt = cand_summary.get("escalation_count")
        fb_cnt = cand_summary.get("fallback_count")
        abst_rate = round(int(abst_cnt) / sample_count, 6) if abst_cnt is not None else None
        esc_rate = round(int(esc_cnt) / sample_count, 6) if esc_cnt is not None else None
        fb_rate = round(int(fb_cnt) / sample_count, 6) if fb_cnt is not None else None
        grader_rate = (
            float(cand_summary["pass_rate"])
            if cand_summary.get("pass_rate") is not None and graded_count > 0
            else None
        )

    for metric_name, val in [
        ("success_rate", success_rate),
        ("grader_pass_rate", grader_rate),
        ("mean_latency_ms", mean_lat),
        ("mean_relative_cost_units", mean_cost),
        ("failure_rate", failure_rate),
    ]:
        if val is None:
            missing.append(f"missing_{metric_name}")

    gate_status = str(ev.get("overall_gate_status", "UNKNOWN"))
    return CandidateBenchmarkMetrics(
        evaluation_id=ev["evaluation_id"],
        candidate_policy_id=ev["candidate_policy_id"],
        candidate_version=int(ev["candidate_version"]),
        candidate_hash=ev["candidate_hash"],
        sample_count=sample_count,
        graded_workload_count=graded_count,
        success_rate=success_rate,
        failure_rate=failure_rate,
        mean_latency_ms=mean_lat,
        median_latency_ms=med_lat,
        mean_relative_cost_units=mean_cost,
        total_relative_cost_units=total_cost,
        abstention_rate=abst_rate,
        escalation_rate=esc_rate,
        fallback_rate=fb_rate,
        grader_pass_rate=grader_rate,
        source_gate_status=gate_status,
        promotion_eligible=gate_status == "PASS",
        missing_evidence_reasons=missing,
    )


def _dominates(a: CandidateBenchmarkMetrics, b: CandidateBenchmarkMetrics) -> bool:
    """Return True iff candidate `a` Pareto-dominates `b` across all 5 metrics."""
    strictly_better = False
    for metric, direction in PARETO_METRIC_DIRECTIONS.items():
        va = getattr(a, metric)
        vb = getattr(b, metric)
        if va is None or vb is None:
            return False
        if direction == "maximize":
            if va < vb:
                return False
            if va > vb:
                strictly_better = True
        else:
            if va > vb:
                return False
            if va < vb:
                strictly_better = True
    return strictly_better


def _compute_pareto(candidates: list[CandidateBenchmarkMetrics]) -> ParetoAnalysisSummary:
    comparable: list[CandidateBenchmarkMetrics] = []
    non_comparable_ids: list[str] = []

    for c in candidates:
        if any(getattr(c, m) is None for m in PARETO_METRIC_DIRECTIONS):
            c.pareto_status = "non_comparable"
            non_comparable_ids.append(c.evaluation_id)
        else:
            comparable.append(c)

    frontier_ids: list[str] = []
    dominated_ids: list[str] = []

    for c in comparable:
        dom_by = [
            other.evaluation_id
            for other in comparable
            if other.evaluation_id != c.evaluation_id and _dominates(other, c)
        ]
        if dom_by:
            c.pareto_status = "dominated"
            c.dominated_by = dom_by
            dominated_ids.append(c.evaluation_id)
        else:
            c.pareto_status = "pareto_frontier"
            c.dominated_by = []
            frontier_ids.append(c.evaluation_id)

    return ParetoAnalysisSummary(
        frontier_evaluation_ids=frontier_ids,
        dominated_evaluation_ids=dominated_ids,
        non_comparable_evaluation_ids=non_comparable_ids,
    )


def _classify_category_signals(
    *,
    b_sr: float | None,
    c_sr: float | None,
    b_fr: float | None,
    c_fr: float | None,
    b_cost: float | None,
    c_cost: float | None,
    b_pass: float | None,
    c_pass: float | None,
) -> tuple[CategoryStatus, str]:
    """Classify category status across reliability, quality, and cost without hiding regressions."""
    eps = 1e-9
    improvements: list[str] = []
    regressions: list[str] = []

    if b_sr is not None and c_sr is not None:
        if c_sr < b_sr - eps:
            regressions.append(f"success_rate {b_sr:.3f}->{c_sr:.3f}")
        elif c_sr > b_sr + eps:
            improvements.append(f"success_rate {b_sr:.3f}->{c_sr:.3f}")

    if b_fr is not None and c_fr is not None:
        if c_fr > b_fr + eps:
            regressions.append(f"failure_rate {b_fr:.3f}->{c_fr:.3f}")
        elif c_fr < b_fr - eps:
            improvements.append(f"failure_rate {b_fr:.3f}->{c_fr:.3f}")

    if b_pass is not None and c_pass is not None:
        if c_pass < b_pass - eps:
            regressions.append(f"grader_pass_rate {b_pass:.3f}->{c_pass:.3f}")
        elif c_pass > b_pass + eps:
            improvements.append(f"grader_pass_rate {b_pass:.3f}->{c_pass:.3f}")

    if b_cost is not None and c_cost is not None:
        if c_cost > b_cost + eps:
            regressions.append(f"mean_cost {b_cost:.4f}->{c_cost:.4f} RCU")
        elif c_cost < b_cost - eps:
            improvements.append(f"mean_cost {b_cost:.4f}->{c_cost:.4f} RCU")

    if regressions and improvements:
        return (
            "mixed",
            f"Mixed signals — regressions ({', '.join(regressions)}) alongside "
            f"improvements ({', '.join(improvements)}).",
        )
    if regressions:
        return "regressed", f"Regressed on: {', '.join(regressions)}."
    if improvements:
        return "improved", f"Improved on: {', '.join(improvements)}."
    return "neutral", "No material change vs baseline across measured metrics."


def _build_category_matrix(
    evaluations: list[dict[str, Any]],
    *,
    min_category_samples: int,
) -> list[CategoryBenchmarkSummary]:
    """Build category-level comparison matrix from real CategoryComparison or outcomes."""
    all_categories: set[str] = set()
    eval_cat_maps: dict[str, dict[str, dict[str, Any]]] = {}

    for ev in evaluations:
        ev_id = ev["evaluation_id"]
        cat_map: dict[str, dict[str, Any]] = {}
        cat_comps = ev.get("category_comparisons") or []

        if cat_comps:
            for item in cat_comps:
                cat = str(item.get("category") or "uncategorized")
                n = int(item.get("workload_count", 0))
                b_sr = item.get("baseline_success_rate")
                c_sr = item.get("candidate_success_rate")
                b_fr = item.get("baseline_failure_rate")
                c_fr = item.get("candidate_failure_rate")
                b_cost = item.get("baseline_mean_cost")
                c_cost = item.get("candidate_mean_cost")
                b_pass = item.get("baseline_pass_rate")
                c_pass = item.get("candidate_pass_rate")
                cat_map[cat] = {
                    "workload_count": n,
                    "baseline_success_rate": float(b_sr) if b_sr is not None else None,
                    "baseline_failure_rate": float(b_fr) if b_fr is not None else None,
                    "candidate_success_rate": float(c_sr) if c_sr is not None else None,
                    "candidate_failure_rate": float(c_fr) if c_fr is not None else None,
                    "baseline_mean_cost_units": float(b_cost) if b_cost is not None else None,
                    "candidate_mean_cost_units": float(c_cost) if c_cost is not None else None,
                    "baseline_grader_pass_rate": float(b_pass) if b_pass is not None else None,
                    "candidate_grader_pass_rate": float(c_pass) if c_pass is not None else None,
                }
                all_categories.add(cat)
        else:
            b_outcomes = ev.get("baseline_outcomes") or []
            c_outcomes = ev.get("candidate_outcomes") or []
            b_grouped: dict[str, list[dict[str, Any]]] = {}
            c_grouped: dict[str, list[dict[str, Any]]] = {}
            for o in b_outcomes:
                b_grouped.setdefault(str(o.get("category") or "uncategorized"), []).append(o)
            for o in c_outcomes:
                c_grouped.setdefault(str(o.get("category") or "uncategorized"), []).append(o)
            for cat in sorted(set(b_grouped) | set(c_grouped)):
                b_rows = b_grouped.get(cat, [])
                c_rows = c_grouped.get(cat, [])
                n = max(len(b_rows), len(c_rows))
                b_sr = (
                    round(sum(1 for r in b_rows if r.get("status") == "completed") / len(b_rows), 6)
                    if b_rows
                    else None
                )
                b_fr = (
                    round(sum(1 for r in b_rows if r.get("status") == "failed") / len(b_rows), 6)
                    if b_rows
                    else None
                )
                c_sr = (
                    round(sum(1 for r in c_rows if r.get("status") == "completed") / len(c_rows), 6)
                    if c_rows
                    else None
                )
                c_fr = (
                    round(sum(1 for r in c_rows if r.get("status") == "failed") / len(c_rows), 6)
                    if c_rows
                    else None
                )
                b_costs = [
                    float(r["relative_cost_units"])
                    for r in b_rows
                    if r.get("relative_cost_units") is not None
                ]
                c_costs = [
                    float(r["relative_cost_units"])
                    for r in c_rows
                    if r.get("relative_cost_units") is not None
                ]
                b_graded = [
                    r["grade"]["passed"]
                    for r in b_rows
                    if isinstance(r.get("grade"), dict) and r["grade"].get("passed") is not None
                ]
                c_graded = [
                    r["grade"]["passed"]
                    for r in c_rows
                    if isinstance(r.get("grade"), dict) and r["grade"].get("passed") is not None
                ]
                cat_map[cat] = {
                    "workload_count": n,
                    "baseline_success_rate": b_sr,
                    "baseline_failure_rate": b_fr,
                    "candidate_success_rate": c_sr,
                    "candidate_failure_rate": c_fr,
                    "baseline_mean_cost_units": (
                        round(sum(b_costs) / len(b_costs), 6)
                        if b_rows and len(b_costs) == len(b_rows)
                        else None
                    ),
                    "candidate_mean_cost_units": (
                        round(sum(c_costs) / len(c_costs), 6)
                        if c_rows and len(c_costs) == len(c_rows)
                        else None
                    ),
                    "baseline_grader_pass_rate": (
                        round(sum(1 for p in b_graded if p is True) / len(b_graded), 6)
                        if b_graded
                        else None
                    ),
                    "candidate_grader_pass_rate": (
                        round(sum(1 for p in c_graded if p is True) / len(c_graded), 6)
                        if c_graded
                        else None
                    ),
                }
                all_categories.add(cat)
        eval_cat_maps[ev_id] = cat_map

    summaries: list[CategoryBenchmarkSummary] = []
    for cat in sorted(all_categories):
        comparisons: list[CategoryCandidateComparison] = []
        has_reg = False
        has_insuff = False
        for ev in evaluations:
            ev_id = ev["evaluation_id"]
            c_info = eval_cat_maps[ev_id].get(cat)
            if c_info is None:
                has_insuff = True
                comparisons.append(
                    CategoryCandidateComparison(
                        evaluation_id=ev_id,
                        candidate_policy_id=ev["candidate_policy_id"],
                        candidate_version=int(ev["candidate_version"]),
                        workload_count=0,
                        status="absent_on_one_side",
                        reason=f"Category '{cat}' absent from evaluation {ev_id}.",
                    )
                )
                continue

            n = c_info["workload_count"]
            if n < min_category_samples or (
                c_info["baseline_success_rate"] is None
                or c_info["candidate_success_rate"] is None
            ):
                has_insuff = True
                status: CategoryStatus = "insufficient_evidence"
                reason = (
                    f"Sample count {n} < min_category_samples ({min_category_samples}) "
                    "or missing baseline/candidate success rate."
                )
            else:
                status, reason = _classify_category_signals(
                    b_sr=c_info["baseline_success_rate"],
                    c_sr=c_info["candidate_success_rate"],
                    b_fr=c_info["baseline_failure_rate"],
                    c_fr=c_info["candidate_failure_rate"],
                    b_cost=c_info["baseline_mean_cost_units"],
                    c_cost=c_info["candidate_mean_cost_units"],
                    b_pass=c_info["baseline_grader_pass_rate"],
                    c_pass=c_info["candidate_grader_pass_rate"],
                )
                if status in ("regressed", "mixed"):
                    has_reg = True

            comparisons.append(
                CategoryCandidateComparison(
                    evaluation_id=ev_id,
                    candidate_policy_id=ev["candidate_policy_id"],
                    candidate_version=int(ev["candidate_version"]),
                    workload_count=n,
                    baseline_success_rate=c_info["baseline_success_rate"],
                    baseline_failure_rate=c_info["baseline_failure_rate"],
                    candidate_success_rate=c_info["candidate_success_rate"],
                    candidate_failure_rate=c_info["candidate_failure_rate"],
                    baseline_mean_cost_units=c_info["baseline_mean_cost_units"],
                    candidate_mean_cost_units=c_info["candidate_mean_cost_units"],
                    baseline_grader_pass_rate=c_info["baseline_grader_pass_rate"],
                    candidate_grader_pass_rate=c_info["candidate_grader_pass_rate"],
                    status=status,
                    reason=reason,
                )
            )
        summaries.append(
            CategoryBenchmarkSummary(
                category=cat,
                min_category_samples=min_category_samples,
                comparisons=comparisons,
                has_regression=has_reg,
                has_insufficient_evidence=has_insuff,
            )
        )
    return summaries


class PolicyBenchmarkService:
    """Validates compatibility, runs Pareto/category analysis, and persists immutable reports."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    def create_benchmark_report(
        self, req: PolicyBenchmarkCreateRequest
    ) -> PolicyBenchmarkReportRecord:
        evaluations: list[dict[str, Any]] = []
        for ev_id in req.evaluation_ids:
            ev = self.store.get_policy_evaluation(ev_id)
            if ev is None:
                raise LookupError(f"Source evaluation '{ev_id}' not found.")
            if ev.get("execution_kind") != "simulated_mock" or ev.get("provider_mode") != "mock":
                raise ValueError(
                    f"Incompatible evidence: evaluation '{ev_id}' is not offline simulated_mock "
                    f"(execution_kind={ev.get('execution_kind')}, "
                    f"provider_mode={ev.get('provider_mode')})."
                )
            evaluations.append(ev)

        anchor = evaluations[0]
        for other in evaluations[1:]:
            if other.get("collection_id") != anchor.get("collection_id"):
                raise ValueError(
                    f"Incompatible evidence (collection_id): '{other['evaluation_id']}' uses "
                    f"'{other.get('collection_id')}' != '{anchor.get('collection_id')}'."
                )
            if other.get("collection_hash") != anchor.get("collection_hash"):
                raise ValueError(
                    f"Incompatible evidence (collection_hash): '{other['evaluation_id']}' hash "
                    "differs from anchor evaluation."
                )
            if (
                other.get("baseline_policy_id") != anchor.get("baseline_policy_id")
                or int(other.get("baseline_version", -1)) != int(anchor.get("baseline_version", -2))
            ):
                raise ValueError(
                    f"Incompatible evidence (baseline_policy): '{other['evaluation_id']}' uses "
                    f"{other.get('baseline_policy_id')}@v{other.get('baseline_version')} != "
                    f"{anchor.get('baseline_policy_id')}@v{anchor.get('baseline_version')}."
                )
            if other.get("baseline_hash") != anchor.get("baseline_hash"):
                raise ValueError(
                    f"Incompatible evidence (baseline_hash): '{other['evaluation_id']}' baseline "
                    "hash differs from anchor evaluation."
                )
            if other.get("routing_strategy") != anchor.get("routing_strategy"):
                raise ValueError(
                    f"Incompatible evidence (routing_strategy): '{other['evaluation_id']}' uses "
                    f"'{other.get('routing_strategy')}' != '{anchor.get('routing_strategy')}'."
                )

        candidates = [_extract_candidate_metrics(ev) for ev in evaluations]
        pareto = _compute_pareto(candidates)
        categories = _build_category_matrix(
            evaluations, min_category_samples=req.min_category_samples
        )

        now_iso = datetime.now(UTC).isoformat()
        report = PolicyBenchmarkReportRecord(
            report_id=f"bmk_{uuid.uuid4().hex[:12]}",
            source_evaluation_ids=list(req.evaluation_ids),
            collection_id=anchor["collection_id"],
            collection_hash=anchor["collection_hash"],
            baseline_policy_id=anchor["baseline_policy_id"],
            baseline_version=int(anchor["baseline_version"]),
            baseline_hash=anchor["baseline_hash"],
            routing_strategy=anchor["routing_strategy"],
            min_category_samples=req.min_category_samples,
            candidates=candidates,
            categories=categories,
            pareto=pareto,
            created_at=now_iso,
        )
        self.store.save_policy_benchmark_report(
            report.model_dump(mode="json"), actor=req.actor
        )
        return report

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

import math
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
    """Measured candidate metrics pinned to a single immutable evaluation.

    Denominators:
    - `sample_count` (`candidate_summary.total_workloads`): denominator for
      `success_rate`, `failure_rate`, `abstention_rate`, `escalation_rate`,
      and `fallback_rate`.
    - `latency_observation_count`: denominator for `mean_latency_ms` / `median_latency_ms`.
    - `cost_observation_count`: denominator for `mean_relative_cost_units`.
    - `graded_workload_count`: denominator for `grader_pass_rate`.
    """

    evaluation_id: str
    candidate_policy_id: str
    candidate_version: int
    candidate_hash: str
    sample_count: int
    latency_observation_count: int | None = None
    cost_observation_count: int | None = None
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
    baseline_cost_observation_count: int | None = None
    candidate_cost_observation_count: int | None = None
    baseline_grader_pass_rate: float | None = None
    candidate_grader_pass_rate: float | None = None
    baseline_grader_observation_count: int | None = None
    candidate_grader_observation_count: int | None = None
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
    calculation_version: str = "sprint8_7_benchmark_v8"
    candidates: list[CandidateBenchmarkMetrics]
    categories: list[CategoryBenchmarkSummary]
    pareto: ParetoAnalysisSummary
    execution_kind: Literal["simulated_mock"] = "simulated_mock"
    created_at: str


def _validate_failed_outcomes(
    *,
    ev_id: str,
    side: Literal["baseline", "candidate"],
    outcomes: list[dict[str, Any]],
) -> None:
    """Reject failed outcomes carrying unexpected measurement or routing-signal fields.

    Matches `WorkloadReplayService` / `aggregate_candidate_outcomes()` invariants:
    failed outcomes must not carry latency, cost, grade, abstention, escalation, or
    fallback measurements.
    """
    for o in outcomes:
        if o.get("status") != "failed":
            continue
        wid = str(o.get("workload_id", "<unknown>"))
        if o.get("latency_ms") is not None:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_latency'): "
                f"failed outcome '{wid}' has unexpected latency_ms={o.get('latency_ms')}."
            )
        if o.get("relative_cost_units") is not None:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_cost'): "
                f"failed outcome '{wid}' has unexpected "
                f"relative_cost_units={o.get('relative_cost_units')}."
            )
        if o.get("grade") is not None:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_grade'): "
                f"failed outcome '{wid}' has unexpected grade."
            )
        if o.get("abstained") is True:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_abstention'): "
                f"failed outcome '{wid}' has unexpected abstained=True."
            )
        if int(o.get("escalation_count") or 0) > 0:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_escalation'): "
                f"failed outcome '{wid}' has unexpected "
                f"escalation_count={o.get('escalation_count')}."
            )
        if o.get("fallback_occurred") is True:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_outcome_fallback'): "
                f"failed outcome '{wid}' has unexpected fallback_occurred=True."
            )


REQUIRED_OUTCOME_BACKED_SUMMARY_FIELDS: tuple[str, ...] = (
    "total_workloads",
    "succeeded",
    "failed",
    "graded_count",
    "passed_count",
    "abstention_count",
    "escalation_count",
    "fallback_count",
    "mean_latency_ms",
    "median_latency_ms",
    "mean_relative_cost_units",
    "total_relative_cost_units",
    "pass_rate",
)

_REQUIRED_OUTCOME_BACKED_INT_FIELDS: tuple[str, ...] = (
    "total_workloads",
    "succeeded",
    "failed",
    "graded_count",
    "passed_count",
    "abstention_count",
    "escalation_count",
    "fallback_count",
)


def _parse_strict_int(val: Any, *, ev_id: str, dim: str, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}'): "
            f"{label} must be an integer, got {type(val).__name__} ({val!r})."
        )
    return val


def _parse_strict_float(val: Any, *, ev_id: str, dim: str, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}'): "
            f"{label} must be numeric, got {type(val).__name__} ({val!r})."
        )
    try:
        fval = float(val)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}'): "
            f"{label} cannot be converted to a finite float ({exc})."
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}'): "
            f"{label} must be a finite number, got {val!r}."
        )
    return fval


def _validate_single_summary(
    *,
    ev_id: str,
    side: Literal["baseline", "candidate"],
    summary: dict[str, Any],
    outcomes: list[dict[str, Any]],
    total_workloads: int,
) -> None:
    """Validate count and metric consistency for one side (baseline or candidate) summary.

    Contract:
    - Outcome-backed records (`outcomes` non-empty): ALL keys in
      `REQUIRED_OUTCOME_BACKED_SUMMARY_FIELDS` are mandatory (distinguishing absent
      keys from explicit `None`), integer count fields must be non-null ints, and
      all counts/metrics are reconciled against completed outcomes in both directions
      using `aggregate_candidate_outcomes()` semantics.
    - Summary-only fallback records (`outcomes` empty): `total_workloads` is mandatory;
      optional count fields (`succeeded`, `failed`, `graded_count`, `passed_count`)
      are validated for bounds and internal consistency when present.
    """
    prefix = f"{side}_summary"
    if not isinstance(summary, dict):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{side}_summary_type'): "
            f"{prefix} must be a JSON object."
        )

    if outcomes:
        _validate_failed_outcomes(ev_id=ev_id, side=side, outcomes=outcomes)
        for req_field in REQUIRED_OUTCOME_BACKED_SUMMARY_FIELDS:
            if req_field not in summary:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_missing_summary_field:{req_field}'): "
                    f"{prefix} is missing required field '{req_field}' "
                    "for outcome-backed evaluation."
                )
        for int_field in _REQUIRED_OUTCOME_BACKED_INT_FIELDS:
            _parse_strict_int(
                summary[int_field],
                ev_id=ev_id,
                dim=f"{side}_{int_field}",
                label=f"{prefix}.{int_field}",
            )

    # Strictly validate optional integer count fields when present (both outcome-backed
    # and summary-only records).
    for int_field in (
        "succeeded",
        "failed",
        "graded_count",
        "passed_count",
        "abstention_count",
        "escalation_count",
        "fallback_count",
    ):
        if int_field in summary:
            parsed = _parse_strict_int(
                summary[int_field],
                ev_id=ev_id,
                dim=f"{side}_{int_field}",
                label=f"{prefix}.{int_field}",
            )
            if parsed < 0:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{int_field}'): "
                    f"{prefix}.{int_field} ({parsed}) must be non-negative."
                )
            if int_field != "escalation_count" and parsed > total_workloads:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{int_field}'): "
                    f"{prefix}.{int_field} ({parsed}) exceeds total_workloads ({total_workloads})."
                )

    # Strictly validate optional numeric measurement fields when present (both
    # outcome-backed and summary-only records).
    for num_field in (
        "mean_latency_ms",
        "median_latency_ms",
        "mean_relative_cost_units",
        "total_relative_cost_units",
        "pass_rate",
    ):
        if num_field in summary and summary[num_field] is not None:
            fnum = _parse_strict_float(
                summary[num_field],
                ev_id=ev_id,
                dim=f"{side}_{num_field}",
                label=f"{prefix}.{num_field}",
            )
            if num_field == "pass_rate" and (fnum < 0.0 or fnum > 1.0):
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_pass_rate'): "
                    f"{prefix}.pass_rate ({fnum}) must be within [0, 1]."
                )

    raw_succ = summary.get("succeeded")
    raw_fail = summary.get("failed")
    if raw_succ is not None and (int(raw_succ) < 0 or int(raw_succ) > total_workloads):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{side}_succeeded_count'): "
            f"{prefix}.succeeded ({int(raw_succ)}) out of bounds for "
            f"total_workloads ({total_workloads})."
        )
    if raw_fail is not None and (int(raw_fail) < 0 or int(raw_fail) > total_workloads):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension '{side}_failed_count'): "
            f"{prefix}.failed ({int(raw_fail)}) out of bounds for "
            f"total_workloads ({total_workloads})."
        )
    if raw_succ is not None and raw_fail is not None:
        if (int(raw_succ) + int(raw_fail)) != total_workloads:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_succeeded_failed_counts'): "
                f"{prefix}.succeeded ({int(raw_succ)}) + failed ({int(raw_fail)}) != "
                f"total_workloads ({total_workloads})."
            )

    succeeded_outcomes = [o for o in outcomes if o.get("status") == "completed"]
    failed_outcomes = [o for o in outcomes if o.get("status") == "failed"]

    if outcomes:
        out_succ = len(succeeded_outcomes)
        out_fail = len(failed_outcomes)
        if raw_succ is not None and int(raw_succ) != out_succ:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_succeeded_count'): "
                f"{prefix}.succeeded ({int(raw_succ)}) != "
                f"{side}_outcomes completed count ({out_succ})."
            )
        if raw_fail is not None and int(raw_fail) != out_fail:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_failed_count'): "
                f"{prefix}.failed ({int(raw_fail)}) != "
                f"{side}_outcomes failed count ({out_fail})."
            )

    raw_graded = summary.get("graded_count")
    if raw_graded is not None:
        gc = int(raw_graded)
        if gc < 0 or gc > total_workloads:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_graded_count'): "
                f"{prefix}.graded_count ({gc}) out of bounds for "
                f"total_workloads ({total_workloads})."
            )
        if outcomes:
            out_graded = sum(
                1
                for o in succeeded_outcomes
                if isinstance(o.get("grade"), dict) and o["grade"].get("passed") is not None
            )
            if gc != out_graded:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_graded_count'): "
                    f"{prefix}.graded_count ({gc}) != "
                    f"{side}_outcomes completed graded count ({out_graded})."
                )

    raw_passed = summary.get("passed_count")
    if raw_passed is not None:
        pc = int(raw_passed)
        max_passed = int(raw_graded) if raw_graded is not None else total_workloads
        if pc < 0 or pc > max_passed:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                f"dimension '{side}_passed_count'): "
                f"{prefix}.passed_count ({pc}) out of bounds (max {max_passed})."
            )
        if outcomes:
            out_passed = sum(
                1
                for o in succeeded_outcomes
                if isinstance(o.get("grade"), dict) and o["grade"].get("passed") is True
            )
            if pc != out_passed:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_passed_count'): "
                    f"{prefix}.passed_count ({pc}) != "
                    f"{side}_outcomes completed passed count ({out_passed})."
                )

    if outcomes:
        exp_abst = sum(1 for o in succeeded_outcomes if o.get("abstained") is True)
        exp_esc = sum(int(o.get("escalation_count") or 0) for o in succeeded_outcomes)
        exp_fb = sum(1 for o in succeeded_outcomes if o.get("fallback_occurred") is True)
        for field, exp_cnt in [
            ("abstention_count", exp_abst),
            ("escalation_count", exp_esc),
            ("fallback_count", exp_fb),
        ]:
            if int(summary[field]) != exp_cnt:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{field}'): "
                    f"{prefix}.{field} ({int(summary[field])}) != "
                    f"{side}_outcomes completed count ({exp_cnt})."
                )

        lats = [
            float(o["latency_ms"]) for o in succeeded_outcomes if o.get("latency_ms") is not None
        ]
        costs = [
            float(o["relative_cost_units"])
            for o in succeeded_outcomes
            if o.get("relative_cost_units") is not None
        ]
        graded = [
            o["grade"]["passed"]
            for o in succeeded_outcomes
            if isinstance(o.get("grade"), dict) and o["grade"].get("passed") is not None
        ]
        exp_metrics: list[tuple[str, float | None, float]] = [
            ("mean_latency_ms", round(sum(lats) / len(lats), 6) if lats else None, 1e-2),
            ("median_latency_ms", round(statistics.median(lats), 6) if lats else None, 1e-2),
            (
                "mean_relative_cost_units",
                round(sum(costs) / len(costs), 6) if costs else None,
                1e-4,
            ),
            ("total_relative_cost_units", round(sum(costs), 6) if costs else None, 1e-4),
            (
                "pass_rate",
                round(sum(1 for p in graded if p is True) / len(graded), 6) if graded else None,
                1e-3,
            ),
        ]
        for field, exp_val, tol in exp_metrics:
            s_val = summary[field]
            if s_val is not None:
                s_num = _parse_strict_float(
                    s_val,
                    ev_id=ev_id,
                    dim=f"{side}_{field}",
                    label=f"{prefix}.{field}",
                )
            else:
                s_num = None
            if s_num is not None and exp_val is None:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{field}'): "
                    f"{prefix}.{field}={s_num} but completed outcomes have no valid observations."
                )
            if s_num is None and exp_val is not None:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{field}'): "
                    f"{prefix}.{field} is None but completed outcomes have valid value ({exp_val})."
                )
            if s_num is not None and exp_val is not None and abs(s_num - float(exp_val)) > tol:
                raise ValueError(
                    f"Evidence integrity error (evaluation '{ev_id}', "
                    f"dimension '{side}_{field}'): "
                    f"{prefix}.{field} ({s_num}) disagrees with "
                    f"completed outcomes ({exp_val})."
                )


def _validate_evaluation_evidence_integrity(ev: dict[str, Any]) -> int:
    """Validate internal consistency of a persisted PolicyEvaluationDetail record.

    Validation rules (fail-closed with ValueError -> HTTP 409):
    1. `candidate_summary.total_workloads` is the authoritative workload denominator
       and must match `evaluation.workload_count` (and `baseline_summary.total_workloads`
       when present).
    2. When `candidate_outcomes` or `baseline_outcomes` are present, their lengths must
       match the authoritative denominator, and both sides must agree on coverage
       (either both present with full coverage, or both absent for summary-only fallback).
    3. Both `baseline_summary` and `candidate_summary` are validated for `succeeded`,
       `failed` (requiring `succeeded + failed == total_workloads` when both are
       present), `graded_count`, and `passed_count` against outcomes when present.

    Returns the validated authoritative workload count (`total_workloads`).
    """
    ev_id = str(ev.get("evaluation_id", "<unknown>"))
    if "candidate_summary" not in ev or not isinstance(ev["candidate_summary"], dict):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension 'candidate_summary_type'): "
            "candidate_summary must be a JSON object."
        )
    if "baseline_summary" not in ev or not isinstance(ev["baseline_summary"], dict):
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension 'baseline_summary_type'): "
            "baseline_summary must be a JSON object."
        )
    cand_summary: dict[str, Any] = ev["candidate_summary"]
    base_summary: dict[str, Any] = ev["baseline_summary"]
    c_outcomes = ev.get("candidate_outcomes") or []
    b_outcomes = ev.get("baseline_outcomes") or []

    if "total_workloads" not in cand_summary:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            "dimension 'candidate_total_workloads'): "
            "candidate_summary is missing required 'total_workloads'."
        )
    total_workloads = _parse_strict_int(
        cand_summary["total_workloads"],
        ev_id=ev_id,
        dim="candidate_total_workloads",
        label="candidate_summary.total_workloads",
    )
    if total_workloads < 0:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            "dimension 'candidate_total_workloads'): "
            f"negative total_workloads ({total_workloads})."
        )

    if "total_workloads" not in base_summary:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            "dimension 'baseline_total_workloads'): "
            "baseline_summary is missing required 'total_workloads'."
        )
    base_total_workloads = _parse_strict_int(
        base_summary["total_workloads"],
        ev_id=ev_id,
        dim="baseline_total_workloads",
        label="baseline_summary.total_workloads",
    )
    if base_total_workloads < 0 or base_total_workloads != total_workloads:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            "dimension 'baseline_total_workloads'): "
            f"baseline_summary.total_workloads ({base_total_workloads}) != "
            f"candidate_summary.total_workloads ({total_workloads})."
        )

    raw_wl_count = ev.get("workload_count")
    if raw_wl_count is not None:
        wl_count = _parse_strict_int(
            raw_wl_count,
            ev_id=ev_id,
            dim="workload_count",
            label="evaluation.workload_count",
        )
        if wl_count != total_workloads:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', dimension 'workload_count'): "
                f"candidate_summary.total_workloads ({total_workloads}) != "
                f"evaluation workload_count ({wl_count})."
            )

    if total_workloads > 0:
        has_c = len(c_outcomes) > 0
        has_b = len(b_outcomes) > 0
        if has_c != has_b:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', dimension 'outcome_coverage'): "
                f"baseline_outcomes ({len(b_outcomes)}) and candidate_outcomes ({len(c_outcomes)}) "
                "coverage disagree."
            )
        if has_c and len(c_outcomes) != total_workloads:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                "dimension 'candidate_outcomes_count'): "
                f"candidate_outcomes length ({len(c_outcomes)}) != "
                f"authoritative total_workloads ({total_workloads})."
            )
        if has_b and len(b_outcomes) != total_workloads:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', "
                "dimension 'baseline_outcomes_count'): "
                f"baseline_outcomes length ({len(b_outcomes)}) != "
                f"authoritative total_workloads ({total_workloads})."
            )
    elif len(c_outcomes) > 0 or len(b_outcomes) > 0:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', dimension 'outcome_coverage'): "
            f"total_workloads is 0 but outcomes are non-empty "
            f"(baseline={len(b_outcomes)}, candidate={len(c_outcomes)})."
        )

    _validate_single_summary(
        ev_id=ev_id,
        side="candidate",
        summary=cand_summary,
        outcomes=c_outcomes,
        total_workloads=total_workloads,
    )
    _validate_single_summary(
        ev_id=ev_id,
        side="baseline",
        summary=base_summary,
        outcomes=b_outcomes,
        total_workloads=total_workloads,
    )

    return total_workloads


def _extract_candidate_metrics(ev: dict[str, Any]) -> CandidateBenchmarkMetrics:
    """Extract sample-count-aware candidate metrics from real PolicyEvaluationDetail.

    Denominators:
    - Workload-level rates (`success_rate`, `failure_rate`, `abstention_rate`,
      `escalation_rate`, `fallback_rate`): authoritative `total_workloads` (`sample_count`).
    - `mean_latency_ms` / `median_latency_ms`: available non-null latency observations
      (`latency_observation_count`).
    - `mean_relative_cost_units`: available non-null RCU observations
      (`cost_observation_count`).
    - `grader_pass_rate`: graded workloads (`graded_workload_count`).

    Never coerces missing measurements to zero.
    """
    sample_count = _validate_evaluation_evidence_integrity(ev)
    cand_summary = ev.get("candidate_summary") or {}
    outcomes = ev.get("candidate_outcomes") or []
    graded_count = int(cand_summary.get("graded_count", 0))
    latency_obs_count: int | None = None
    cost_obs_count: int | None = None
    missing: list[str] = []

    if sample_count <= 0:
        missing.append("zero_evaluated_workloads")
        return CandidateBenchmarkMetrics(
            evaluation_id=ev["evaluation_id"],
            candidate_policy_id=ev["candidate_policy_id"],
            candidate_version=int(ev["candidate_version"]),
            candidate_hash=ev["candidate_hash"],
            sample_count=0,
            latency_observation_count=0,
            cost_observation_count=0,
            graded_workload_count=0,
            source_gate_status=str(ev.get("overall_gate_status", "UNKNOWN")),
            promotion_eligible=str(ev.get("overall_gate_status", "")) == "PASS",
            missing_evidence_reasons=missing,
        )

    if outcomes:
        # `sample_count` is already verified == len(outcomes) == total_workloads.
        # Per `aggregate_candidate_outcomes()`, latency/cost/grader/abstention/
        # escalation/fallback are derived strictly from completed outcomes.
        succeeded_outcomes = [o for o in outcomes if o.get("status") == "completed"]
        failed_outcomes = [o for o in outcomes if o.get("status") == "failed"]
        success_rate: float | None = round(len(succeeded_outcomes) / sample_count, 6)
        failure_rate: float | None = round(len(failed_outcomes) / sample_count, 6)

        lats = [
            float(o["latency_ms"])
            for o in succeeded_outcomes
            if o.get("latency_ms") is not None
        ]
        latency_obs_count = len(lats)
        mean_lat = round(sum(lats) / len(lats), 6) if lats else None
        med_lat = round(statistics.median(lats), 6) if lats else None

        costs = [
            float(o["relative_cost_units"])
            for o in succeeded_outcomes
            if o.get("relative_cost_units") is not None
        ]
        cost_obs_count = len(costs)
        mean_cost = round(sum(costs) / len(costs), 6) if costs else None
        total_cost = round(sum(costs), 6) if costs else None

        # Denominator for abstention, escalation, and fallback rates is authoritative sample_count
        abst = sum(1 for o in succeeded_outcomes if o.get("abstained") is True)
        esc = sum(int(o.get("escalation_count") or 0) for o in succeeded_outcomes)
        fb = sum(1 for o in succeeded_outcomes if o.get("fallback_occurred") is True)
        abst_rate: float | None = round(abst / sample_count, 6)
        esc_rate: float | None = round(esc / sample_count, 6)
        fb_rate: float | None = round(fb / sample_count, 6)

        graded = [
            o["grade"]["passed"]
            for o in succeeded_outcomes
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
        latency_observation_count=latency_obs_count,
        cost_observation_count=cost_obs_count,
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


def _aggregate_categories_from_outcomes(
    b_outcomes: list[dict[str, Any]],
    c_outcomes: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate category-level metrics directly from baseline and candidate outcomes."""
    b_grouped: dict[str, list[dict[str, Any]]] = {}
    c_grouped: dict[str, list[dict[str, Any]]] = {}
    for o in b_outcomes:
        b_grouped.setdefault(str(o.get("category") or "uncategorized"), []).append(o)
    for o in c_outcomes:
        c_grouped.setdefault(str(o.get("category") or "uncategorized"), []).append(o)

    cat_map: dict[str, dict[str, Any]] = {}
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
            "baseline_count": len(b_rows),
            "candidate_count": len(c_rows),
            "baseline_success_rate": b_sr,
            "baseline_failure_rate": b_fr,
            "candidate_success_rate": c_sr,
            "candidate_failure_rate": c_fr,
            "baseline_mean_cost_units": (
                round(sum(b_costs) / len(b_costs), 6) if b_costs else None
            ),
            "candidate_mean_cost_units": (
                round(sum(c_costs) / len(c_costs), 6) if c_costs else None
            ),
            "baseline_cost_observation_count": len(b_costs),
            "candidate_cost_observation_count": len(c_costs),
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
            "baseline_grader_observation_count": len(b_graded),
            "candidate_grader_observation_count": len(c_graded),
        }
    return cat_map


def _reconcile_category_comparison_with_outcomes(
    *,
    ev_id: str,
    cat: str,
    comp: dict[str, Any],
    out_cat: dict[str, Any] | None,
) -> None:
    """Reject contradictory CategoryComparison records against underlying outcomes."""
    comp_n = int(comp.get("workload_count", 0))
    if out_cat is None:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            f"dimension 'extra_category_comparison:{cat}'): "
            f"CategoryComparison category '{cat}' (workload_count={comp_n}) "
            "does not exist in underlying outcomes."
        )

    if comp_n != out_cat["workload_count"]:
        raise ValueError(
            f"Evidence integrity error (evaluation '{ev_id}', "
            f"dimension 'category_workload_count:{cat}'): "
            f"CategoryComparison workload_count ({comp_n}) != "
            f"outcome count ({out_cat['workload_count']})."
        )

    tol = 1e-4
    metric_pairs = [
        ("candidate_mean_cost_units", "candidate_mean_cost", "category_cost"),
        ("baseline_mean_cost_units", "baseline_mean_cost", "category_cost"),
        ("candidate_grader_pass_rate", "candidate_pass_rate", "category_grader"),
        ("baseline_grader_pass_rate", "baseline_pass_rate", "category_grader"),
        ("candidate_success_rate", "candidate_success_rate", "category_success_rate"),
        ("baseline_success_rate", "baseline_success_rate", "category_success_rate"),
        ("candidate_failure_rate", "candidate_failure_rate", "category_failure_rate"),
        ("baseline_failure_rate", "baseline_failure_rate", "category_failure_rate"),
    ]
    for out_key, comp_key, dim in metric_pairs:
        c_val = comp.get(out_key)
        o_val = out_cat.get(out_key)
        if c_val is not None and o_val is None:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}:{cat}'): "
                f"CategoryComparison reports {comp_key}={c_val} "
                "but underlying outcomes have no valid observations."
            )
        if c_val is None and o_val is not None:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}:{cat}'): "
                f"CategoryComparison omits {comp_key} "
                f"but underlying outcomes have valid measurement ({o_val})."
            )
        if c_val is not None and o_val is not None and abs(float(c_val) - float(o_val)) > tol:
            raise ValueError(
                f"Evidence integrity error (evaluation '{ev_id}', dimension '{dim}:{cat}'): "
                f"CategoryComparison {comp_key} ({c_val}) disagrees with "
                f"underlying outcomes ({o_val})."
            )


def _build_category_matrix(
    evaluations: list[dict[str, Any]],
    *,
    min_category_samples: int,
) -> list[CategoryBenchmarkSummary]:
    """Build category-level comparison matrix, reconciling CategoryComparison with outcomes."""
    all_categories: set[str] = set()
    eval_cat_maps: dict[str, dict[str, dict[str, Any]]] = {}

    for ev in evaluations:
        ev_id = ev["evaluation_id"]
        cat_map: dict[str, dict[str, Any]] = {}
        cat_comps = ev.get("category_comparisons") or []
        b_outcomes = ev.get("baseline_outcomes") or []
        c_outcomes = ev.get("candidate_outcomes") or []
        has_outcomes = bool(b_outcomes or c_outcomes)
        outcome_cat_map = (
            _aggregate_categories_from_outcomes(b_outcomes, c_outcomes) if has_outcomes else {}
        )

        if cat_comps:
            seen_cats: set[str] = set()
            for item in cat_comps:
                cat = str(item.get("category") or "uncategorized")
                if cat in seen_cats:
                    raise ValueError(
                        f"Evidence integrity error (evaluation '{ev_id}', "
                        f"dimension 'duplicate_category_comparison:{cat}'): "
                        f"duplicate CategoryComparison entry for category '{cat}'."
                    )
                seen_cats.add(cat)
                n = int(item.get("workload_count", 0))
                b_sr = item.get("baseline_success_rate")
                c_sr = item.get("candidate_success_rate")
                b_fr = item.get("baseline_failure_rate")
                c_fr = item.get("candidate_failure_rate")
                b_cost = item.get("baseline_mean_cost")
                c_cost = item.get("candidate_mean_cost")
                b_pass = item.get("baseline_pass_rate")
                c_pass = item.get("candidate_pass_rate")
                out_cat = outcome_cat_map.get(cat) if has_outcomes else None
                entry = {
                    "workload_count": n,
                    "baseline_success_rate": float(b_sr) if b_sr is not None else None,
                    "baseline_failure_rate": float(b_fr) if b_fr is not None else None,
                    "candidate_success_rate": float(c_sr) if c_sr is not None else None,
                    "candidate_failure_rate": float(c_fr) if c_fr is not None else None,
                    "baseline_mean_cost_units": float(b_cost) if b_cost is not None else None,
                    "candidate_mean_cost_units": float(c_cost) if c_cost is not None else None,
                    "baseline_cost_observation_count": (
                        out_cat["baseline_cost_observation_count"] if out_cat is not None else None
                    ),
                    "candidate_cost_observation_count": (
                        out_cat["candidate_cost_observation_count"] if out_cat is not None else None
                    ),
                    "baseline_grader_pass_rate": float(b_pass) if b_pass is not None else None,
                    "candidate_grader_pass_rate": float(c_pass) if c_pass is not None else None,
                    "baseline_grader_observation_count": (
                        out_cat["baseline_grader_observation_count"]
                        if out_cat is not None
                        else None
                    ),
                    "candidate_grader_observation_count": (
                        out_cat["candidate_grader_observation_count"]
                        if out_cat is not None
                        else None
                    ),
                }
                if has_outcomes:
                    _reconcile_category_comparison_with_outcomes(
                        ev_id=ev_id,
                        cat=cat,
                        comp=entry,
                        out_cat=out_cat,
                    )
                cat_map[cat] = entry
                all_categories.add(cat)
            if has_outcomes:
                omitted = sorted(set(outcome_cat_map) - seen_cats)
                if omitted:
                    raise ValueError(
                        f"Evidence integrity error (evaluation '{ev_id}', "
                        f"dimension 'missing_category_comparison:{omitted[0]}'): "
                        f"outcome category '{omitted[0]}' is omitted from "
                        "persisted category_comparisons."
                    )
        elif has_outcomes:
            for cat, entry in outcome_cat_map.items():
                cat_map[cat] = entry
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
                    baseline_cost_observation_count=c_info.get(
                        "baseline_cost_observation_count"
                    ),
                    candidate_cost_observation_count=c_info.get(
                        "candidate_cost_observation_count"
                    ),
                    baseline_grader_pass_rate=c_info["baseline_grader_pass_rate"],
                    candidate_grader_pass_rate=c_info["candidate_grader_pass_rate"],
                    baseline_grader_observation_count=c_info.get(
                        "baseline_grader_observation_count"
                    ),
                    candidate_grader_observation_count=c_info.get(
                        "candidate_grader_observation_count"
                    ),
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

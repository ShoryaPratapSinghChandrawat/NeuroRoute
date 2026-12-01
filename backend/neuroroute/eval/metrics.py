"""Section 8 & 12AV evaluation metrics with group-level bootstrap CIs (Phase 3A)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def _ratio(num: int, den: int) -> dict[str, Any]:
    """Return value + display string; N/A when denominator is 0 (never 0)."""
    if den == 0:
        return {"value": None, "num": 0, "den": 0, "display": "N/A (0/0)"}
    val = round(num / den, 4)
    return {"value": val, "num": num, "den": den, "display": f"{val:.3f} ({num}/{den})"}


def compute_ece_brier(rows: list[dict[str, Any]], n_bins: int = 10) -> dict[str, Any]:
    """Compute ECE and Brier score strictly on answered (non-abstained) rows."""
    answered = [
        r
        for r in rows
        if r.get("completed") and not r.get("abstained") and r.get("correct") is not None
    ]
    n = len(answered)
    if n == 0:
        return {
            "ece": None,
            "brier": None,
            "n_answered": 0,
            "note": "Abstentions excluded (n_answered=0 -> N/A)",
        }

    confs = np.array([float(r.get("confidence", 0.5)) for r in answered], dtype=float)
    ys = np.array([1.0 if r.get("correct") else 0.0 for r in answered], dtype=float)
    brier = float(np.mean((confs - ys) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_c = float(np.mean(confs[mask]))
            avg_a = float(np.mean(ys[mask]))
            ece += (cnt / n) * abs(avg_a - avg_c)
            bins_out.append(
                {
                    "bin_lo": round(float(lo), 2),
                    "bin_hi": round(float(hi), 2),
                    "count": cnt,
                    "mean_conf": round(avg_c, 4),
                    "accuracy": round(avg_a, 4),
                }
            )
    return {
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "n_answered": n,
        "bins": bins_out,
        "note": "Abstentions excluded per Section 8 / 12AV.",
    }


def group_bootstrap_ci(
    rows: list[dict[str, Any]],
    metric_fn,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """95% group-level bootstrap CI resampling independent group_ids."""
    by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("completed"):
            by_g[str(r.get("group_id", r.get("id")))].append(r)
    groups = sorted(by_g.keys())
    n_groups = len(groups)
    if n_groups == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_groups": 0}

    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        picked = rng.choice(groups, size=n_groups, replace=True)
        boot_rows = [r for g in picked for r in by_g[str(g)]]
        val = metric_fn(boot_rows)
        if val is not None:
            samples.append(float(val))
    if not samples:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_groups": n_groups}
    arr = np.array(samples, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "n_groups": n_groups,
    }


def paired_group_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_fn,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired group-level bootstrap for (mode_a - mode_b) across shared group_ids."""
    ga: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gb: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        if r.get("completed"):
            ga[str(r.get("group_id", r.get("id")))].append(r)
    for r in rows_b:
        if r.get("completed"):
            gb[str(r.get("group_id", r.get("id")))].append(r)
    shared = sorted(set(ga.keys()) & set(gb.keys()))
    n_groups = len(shared)
    if n_groups == 0:
        return {"diff_mean": None, "ci_low": None, "ci_high": None, "n_groups": 0}

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        picked = rng.choice(shared, size=n_groups, replace=True)
        ra = [r for g in picked for r in ga[str(g)]]
        rb = [r for g in picked for r in gb[str(g)]]
        va, vb = metric_fn(ra), metric_fn(rb)
        if va is not None and vb is not None:
            diffs.append(float(va) - float(vb))
    if not diffs:
        return {"diff_mean": None, "ci_low": None, "ci_high": None, "n_groups": n_groups}
    arr = np.array(diffs, dtype=float)
    return {
        "diff_mean": round(float(np.mean(arr)), 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "n_groups": n_groups,
    }


def compute_mode_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all Section 8 / 12AV metrics for one mode's completed rows."""
    completed = [r for r in rows if r.get("completed")]
    incomplete = len(rows) - len(completed)
    n = len(completed)

    ca = sum(1 for r in completed if r.get("outcome") == "correct_answer")
    ia = sum(1 for r in completed if r.get("outcome") == "incorrect_answer")
    aa = sum(1 for r in completed if r.get("outcome") == "appropriate_abstention")
    ina = sum(1 for r in completed if r.get("outcome") == "inappropriate_abstention")

    answered = ca + ia
    abstained = aa + ina
    should_abstain_total = sum(1 for r in completed if r.get("should_abstain"))

    # Verifier catch rate & false-alarm rate (among rows where verifier ran)
    ver_rows = [r for r in completed if r.get("verifier_ran")]
    ver_bad = [
        r for r in ver_rows if r.get("outcome") in ("incorrect_answer", "appropriate_abstention")
    ]
    ver_good = [r for r in ver_rows if r.get("outcome") == "correct_answer"]
    ver_catch = _ratio(sum(1 for r in ver_bad if r.get("verifier_flagged")), len(ver_bad))
    ver_far = _ratio(sum(1 for r in ver_good if r.get("verifier_flagged")), len(ver_good))

    costs = [float(r.get("cost_units", 0.0)) for r in completed]
    cn_lat = [float(r.get("cache_neutral_latency_ms", 0.0)) for r in completed]
    wc_lat = [float(r.get("wall_clock_latency_ms", 0.0)) for r in completed]
    esc_cnt = sum(1 for r in completed if r.get("escalated"))

    # Category subgroups
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in completed:
        by_cat[str(r.get("category", "?"))].append(r)
    subgroups: dict[str, Any] = {}
    for cat in sorted(by_cat.keys()):
        crows = by_cat[cat]
        c_ok = sum(
            1 for r in crows if r.get("outcome") in ("correct_answer", "appropriate_abstention")
        )
        subgroups[cat] = {
            "n": len(crows),
            "behavioural_accuracy": _ratio(c_ok, len(crows)),
            "mean_cost_units": round(
                float(np.mean([float(r.get("cost_units", 0.0)) for r in crows])), 4
            ),
        }

    # Tier distribution
    tier_dist: dict[str, dict[str, int]] = defaultdict(lambda: {"S": 0, "M": 0, "L": 0})
    for r in completed:
        t = str(r.get("final_tier", "S"))
        if t in ("S", "M", "L"):
            tier_dist[str(r.get("category", "?"))][t] += 1

    def _beh_acc_fn(rs: list[dict[str, Any]]) -> float | None:
        if not rs:
            return None
        ok = sum(1 for r in rs if r.get("outcome") in ("correct_answer", "appropriate_abstention"))
        return ok / len(rs)

    def _cost_fn(rs: list[dict[str, Any]]) -> float | None:
        return float(np.mean([float(r.get("cost_units", 0.0)) for r in rs])) if rs else None

    return {
        "n_completed": n,
        "n_incomplete": incomplete,
        "outcomes": {
            "correct_answer": ca,
            "incorrect_answer": ia,
            "appropriate_abstention": aa,
            "inappropriate_abstention": ina,
        },
        "behavioural_accuracy": _ratio(ca + aa, n),
        "behavioural_accuracy_ci95": group_bootstrap_ci(completed, _beh_acc_fn),
        "coverage": _ratio(answered, n),
        "selective_accuracy": _ratio(ca, answered),
        "selective_risk": _ratio(ia, answered),
        "abstention_precision": _ratio(aa, abstained),
        "abstention_recall": _ratio(aa, should_abstain_total),
        "verifier_catch_rate": ver_catch,
        "verifier_false_alarm_rate": ver_far,
        "escalation_rate": _ratio(esc_cnt, n),
        "escalation_count": esc_cnt,
        "unverified_count": sum(1 for r in completed if not r.get("verifier_ran")),
        "mean_cost_units": round(float(np.mean(costs)), 4) if costs else 0.0,
        "median_cost_units": round(float(np.median(costs)), 4) if costs else 0.0,
        "p95_cost_units": round(float(np.percentile(costs, 95)), 4) if costs else 0.0,
        "mean_cost_ci95": group_bootstrap_ci(completed, _cost_fn),
        "mean_cache_neutral_latency_ms": round(float(np.mean(cn_lat)), 2) if cn_lat else 0.0,
        "median_cache_neutral_latency_ms": round(float(np.median(cn_lat)), 2) if cn_lat else 0.0,
        "p95_cache_neutral_latency_ms": round(float(np.percentile(cn_lat, 95)), 2)
        if cn_lat
        else 0.0,
        "mean_wall_clock_latency_ms": round(float(np.mean(wc_lat)), 2) if wc_lat else 0.0,
        "routing_efficiency": (
            round(((ca + aa) / n) / float(np.mean(costs)), 4)
            if (n > 0 and costs and float(np.mean(costs)) > 0)
            else None
        ),
        "calibration": {
            **compute_ece_brier(completed),
            "n_abstained_excluded": abstained,
            "ece_ci95": group_bootstrap_ci(
                completed, lambda rs: compute_ece_brier(rs).get("ece"), n_boot=200
            ),
            "brier_ci95": group_bootstrap_ci(
                completed, lambda rs: compute_ece_brier(rs).get("brier"), n_boot=200
            ),
        },
        "subgroups": subgroups,
        "tier_distribution_by_category": dict(sorted(tier_dist.items())),
    }

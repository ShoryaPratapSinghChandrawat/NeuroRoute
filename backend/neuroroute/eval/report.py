# ruff: noqa: E501
"""Generate results/summary.json, results/tables.md, and all 8 charts (Section 8, Phase 3A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from neuroroute.core.schemas import ProviderMode, SplitName  # noqa: E402
from neuroroute.eval.metrics import compute_mode_metrics, paired_group_bootstrap  # noqa: E402


def _load_mode_rows(
    results_dir: Path, provider_mode: ProviderMode
) -> dict[str, list[dict[str, Any]]]:
    mode_rows: dict[str, list[dict[str, Any]]] = {}
    suffix = f".{provider_mode}.jsonl"
    for p in sorted(results_dir.glob(f"runs_*{suffix}")):
        mode = p.name.removeprefix("runs_").removesuffix(suffix)
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mode_rows[mode] = rows
    return mode_rows


def _generate_charts(
    charts_dir: Path,
    mode_metrics: dict[str, dict[str, Any]],
    banner: str,
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    modes = [m for m in mode_metrics if mode_metrics[m].get("n_completed", 0) > 0]

    # 1. Pareto: Relative Cost vs Behavioural Accuracy
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pts = []
    for m in modes:
        c = mode_metrics[m]["mean_cost_units"]
        a = mode_metrics[m]["behavioural_accuracy"]["value"] or 0.0
        pts.append((c, a, m))
        ax.scatter(c, a, s=70)
        ax.annotate(m, (c, a), xytext=(4, 4), textcoords="offset points", fontsize=8)
    # Pareto frontier
    pts_sorted = sorted(pts, key=lambda x: (x[0], -x[1]))
    frontier = []
    best_a = -1.0
    for c, a, _ in pts_sorted:
        if a > best_a:
            frontier.append((c, a))
            best_a = a
    if len(frontier) >= 2:
        ax.plot(
            [p[0] for p in frontier],
            [p[1] for p in frontier],
            "--",
            color="tab:red",
            label="Pareto frontier",
        )
        ax.legend(fontsize=8)
    ax.set_xlabel("Mean Relative Cost Units")
    ax.set_ylabel("Behavioural Accuracy")
    ax.set_title(f"Cost vs Behavioural Accuracy ({banner})")
    p1 = charts_dir / "01_pareto_cost_vs_accuracy.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    written.append(str(p1))

    # 2. Mean and p95 cache-neutral latency
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(modes))
    means = [mode_metrics[m]["mean_cache_neutral_latency_ms"] for m in modes]
    p95s = [mode_metrics[m]["p95_cache_neutral_latency_ms"] for m in modes]
    ax.bar(x - 0.18, means, width=0.35, label="Mean (cache-neutral ms)")
    ax.bar(x + 0.18, p95s, width=0.35, label="p95 (cache-neutral ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Cache-Neutral Latency Mean & p95 ({banner})")
    ax.legend(fontsize=8)
    p2 = charts_dir / "02_latency_mean_p95.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    written.append(str(p2))

    # 3. Mean cost bars
    fig, ax = plt.subplots(figsize=(8, 4.5))
    costs = [mode_metrics[m]["mean_cost_units"] for m in modes]
    ax.bar(modes, costs, color="tab:blue")
    ax.set_xticklabels(modes, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Mean Relative Cost Units")
    ax.set_title(f"Mean Cost Units by Mode ({banner})")
    p3 = charts_dir / "03_mean_cost.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    written.append(str(p3))

    # 4. Stacked tier distribution per category (adaptive_cold)
    ref_mode = "adaptive_cold" if "adaptive_cold" in mode_metrics else (modes[0] if modes else "")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if ref_mode:
        td = mode_metrics[ref_mode]["tier_distribution_by_category"]
        cats = sorted(td.keys())
        s_vals = np.array([td[c]["S"] for c in cats])
        m_vals = np.array([td[c]["M"] for c in cats])
        l_vals = np.array([td[c]["L"] for c in cats])
        ax.bar(cats, s_vals, label="S")
        ax.bar(cats, m_vals, bottom=s_vals, label="M")
        ax.bar(cats, l_vals, bottom=s_vals + m_vals, label="L")
        ax.legend(fontsize=8)
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title(f"Tier Distribution per Category — {ref_mode} ({banner})")
    p4 = charts_dir / "04_tier_distribution_by_category.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=120)
    plt.close(fig)
    written.append(str(p4))

    # 5. Reliability diagram (ECE & Brier, excluding abstentions)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    if ref_mode:
        cal = mode_metrics[ref_mode]["calibration"]
        bins = cal.get("bins", [])
        if bins:
            ax.plot(
                [b["mean_conf"] for b in bins], [b["accuracy"] for b in bins], "o-", label=ref_mode
            )
        ax.set_title(
            f"Reliability ({ref_mode}, ECE={cal.get('ece')}, Brier={cal.get('brier')}, abstentions excl.)\n{banner}",
            fontsize=9,
        )
    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.legend(fontsize=8)
    p5 = charts_dir / "05_reliability_diagram.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=120)
    plt.close(fig)
    written.append(str(p5))

    # 6. Escalation rate & abstention precision
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    esc = [mode_metrics[m]["escalation_rate"]["value"] or 0.0 for m in modes]
    ap_raw = [mode_metrics[m]["abstention_precision"]["value"] for m in modes]
    ap = [v if v is not None else 0.0 for v in ap_raw]
    ax.bar(x - 0.18, esc, width=0.35, label="Escalation Rate")
    ax.bar(x + 0.18, ap, width=0.35, label="Abstention Precision (N/A labelled)")
    for idx, v in enumerate(ap_raw):
        if v is None:
            ax.text(
                x[idx] + 0.18,
                0.02,
                "N/A",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#475569",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=25, ha="right", fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Rate", fontsize=10)
    ax.set_title(f"Escalation Rate & Abstention Precision ({banner})")
    ax.legend(fontsize=9)
    p6 = charts_dir / "06_escalation_and_abstain.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=120)
    plt.close(fig)
    written.append(str(p6))

    # 7. Ablation impact (adaptive_cold vs no_escalation)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ab_modes = [
        m for m in ("adaptive_cold", "adaptive_tuned", "no_escalation") if m in mode_metrics
    ]
    ab_acc = [mode_metrics[m]["behavioural_accuracy"]["value"] or 0.0 for m in ab_modes]
    ax.bar(ab_modes, ab_acc, color=["tab:green", "tab:blue", "tab:orange"][: len(ab_modes)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Behavioural Accuracy")
    ax.set_title(f"Adaptive & Ablation Impact ({banner})")
    p7 = charts_dir / "07_ablation_impact.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=120)
    plt.close(fig)
    written.append(str(p7))

    # 8. Cold vs trusted-trained status (SKIPPED when no trusted artifact exists)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"Cold vs Trusted-Trained Comparison\n\nSTATUS: SKIPPED\nReason: no trusted trained artifact\n(optional SHOULD learner deferred)\n\n[{banner}]",
        ha="center",
        va="center",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "#f1f5f9", "edgecolor": "#64748b"},
    )
    p8 = charts_dir / "08_cold_vs_trained_status.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=120)
    plt.close(fig)
    written.append(str(p8))

    return written


def generate_report(
    project_root: Path,
    *,
    provider_mode: ProviderMode = "mock",
    split: SplitName = "val",
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Build summary.json, tables.md, and all 8 charts in results_dir."""
    out_dir = results_dir if results_dir is not None else (project_root / "results")
    charts_dir = out_dir / "charts"
    mode_rows = _load_mode_rows(out_dir, provider_mode)

    mode_metrics = {m: compute_mode_metrics(rows) for m, rows in mode_rows.items()}

    # Paired group bootstrap: adaptive_cold vs EVERY baseline
    paired_vs_baselines: dict[str, Any] = {}
    if "adaptive_cold" in mode_rows:
        for bmode in ("fixed_small", "fixed_medium", "fixed_large", "fixed_max", "static_rules"):
            if bmode in mode_rows:
                paired_vs_baselines[bmode] = paired_group_bootstrap(
                    mode_rows["adaptive_cold"],
                    mode_rows[bmode],
                    lambda rs: (
                        sum(
                            1
                            for r in rs
                            if r.get("outcome") in ("correct_answer", "appropriate_abstention")
                        )
                        / len(rs)
                        if rs
                        else None
                    ),
                )

    # Cost savings vs fixed_large and fixed_max
    savings: dict[str, Any] = {}
    if "adaptive_cold" in mode_metrics:
        ac_c = mode_metrics["adaptive_cold"]["mean_cost_units"]
        for ref in ("fixed_large", "fixed_max"):
            if ref in mode_metrics and mode_metrics[ref]["mean_cost_units"] > 0:
                ref_c = mode_metrics[ref]["mean_cost_units"]
                savings[f"vs_{ref}_pct"] = round((1.0 - ac_c / ref_c) * 100.0, 2)

    banner = f"{provider_mode.upper()} | split={split}"
    chart_files = _generate_charts(charts_dir, mode_metrics, banner)

    targets_status = "NOT MET (MOCK validation)"
    if "adaptive_cold" in mode_metrics and "fixed_large" in mode_metrics:
        ac_acc = mode_metrics["adaptive_cold"]["behavioural_accuracy"]["value"] or 0.0
        fl_acc = mode_metrics["fixed_large"]["behavioural_accuracy"]["value"] or 0.0
        ac_c = mode_metrics["adaptive_cold"]["mean_cost_units"]
        fl_c = mode_metrics["fixed_large"]["mean_cost_units"]
        targets_status = (
            f"SECTION 8 TARGETS MISSED on {provider_mode.upper()} validation: "
            f"adaptive_cold beh_acc={ac_acc:.3f} vs fixed_large={fl_acc:.3f} "
            f"(delta={ac_acc - fl_acc:+.3f}), mean_cost={ac_c:.3f} vs fixed_large={fl_c:.3f} "
            f"(savings={savings.get('vs_fixed_large_pct', 0.0):+.2f}% vs fixed_large, "
            f"{savings.get('vs_fixed_max_pct', 0.0):+.2f}% vs fixed_max)."
        )

    summary = {
        "banner": (
            "MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE"
            if provider_mode == "mock"
            else f"LIVE EVALUATION ({split})"
        ),
        "provider_mode": provider_mode,
        "split": split,
        "section_8_targets_assessment": targets_status,
        "cost_savings_adaptive_cold": savings,
        "modes": mode_metrics,
        "adaptive_tuned": (
            {"status": "COMPLETED"}
            if "adaptive_tuned" in mode_metrics
            else {
                "status": "SKIPPED",
                "reason": "no feasible policy on validation (best candidate < best_fixed - 0.01)",
            }
        ),
        "adaptive_trained": (
            {"status": "COMPLETED"}
            if "adaptive_trained" in mode_metrics
            else {
                "status": "SKIPPED",
                "reason": "no trusted trained artifact (optional SHOULD learner deferred)",
            }
        ),
        "paired_bootstrap_adaptive_cold_vs_baselines": paired_vs_baselines,
        "charts": chart_files,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # Build results/tables.md
    ac_m = mode_metrics.get("adaptive_cold", {})
    fm_m = mode_metrics.get("fixed_max", {})
    ac_acc = (ac_m.get("behavioural_accuracy") or {}).get("value") or 0.0
    fm_acc = (fm_m.get("behavioural_accuracy") or {}).get("value") or 0.0
    acc_delta_pp = (ac_acc - fm_acc) * 100.0
    t1_pass = acc_delta_pp >= -2.0
    cost_sav_fm = savings.get("vs_fixed_max_pct", 0.0)
    t2_pass = cost_sav_fm >= 40.0
    ac_lat = float(ac_m.get("mean_cache_neutral_latency_ms") or 0.0)
    fm_lat = float(fm_m.get("mean_cache_neutral_latency_ms") or 0.0)
    lat_sav_fm = ((fm_lat - ac_lat) / fm_lat * 100.0) if fm_lat > 0 else 0.0
    t3_pass = lat_sav_fm >= 30.0
    targets_headline = (
        f"vs `fixed_max` (B4): Target 1 (within 2pp acc)={'PASS' if t1_pass else 'MISSED'} "
        f"({acc_delta_pp:+.2f}pp), Target 2 (>=40% cost savings)={'PASS' if t2_pass else 'MISSED'} "
        f"({cost_sav_fm:+.2f}%), Target 3 (>=30% latency savings)={'PASS' if t3_pass else 'MISSED'} "
        f"({lat_sav_fm:+.2f}%)."
    )
    lines = [
        f"# NeuroRoute Evaluation Report — **{banner}**",
        "",
        f"> **{summary['banner']}**",
        "",
        f"*Provenance: generated from a `{provider_mode}` validation run (`split={split}`, `n={ac_m.get('n_completed', 0)}`). Routing Efficiency = `behavioural_accuracy / mean_cost_units`.*",
        "",
        f"**Section 8 Targets Assessment (vs `fixed_max` / B4):** {targets_headline}",
        "",
        f"- **Section 8 Target 1 (Accuracy vs B4 `fixed_max`, SPEC Section 8):** within 2 percentage points of `fixed_max` — measured `{ac_acc:.3f}` vs `{fm_acc:.3f}` (`{acc_delta_pp:+.2f}pp`) → **{'PASS' if t1_pass else 'MISSED'}**.",
        f"- **Section 8 Target 2 (Cost savings vs B4 `fixed_max`):** >= 40% cost reduction vs `fixed_max` — measured `{cost_sav_fm:+.2f}%` (vs `fixed_large`: `{savings.get('vs_fixed_large_pct', 0.0):+.2f}%`) → **{'PASS' if t2_pass else 'MISSED'}**.",
        f"- **Section 8 Target 3 (Latency reduction vs B4 `fixed_max`):** >= 30% mean cache-neutral latency reduction vs `fixed_max` — measured `{ac_lat:.1f}ms` vs `{fm_lat:.1f}ms` (`{lat_sav_fm:+.2f}%`) → **{'PASS' if t3_pass else 'MISSED'}**.",
        "",
        "## Main Comparison Table (Cache-Neutral Latency vs Wall-Clock Reported Separately)",
        "",
        "| Mode | n | Beh. Acc (95% CI) | Coverage | Sel. Acc | Sel. Risk | Abs. Prec | Abs. Rec | Ver. Catch | Ver. FAR | Unver. | Esc. Rate | Mean / Med / p95 Cost | Routing Eff. | Mean / Med / p95 CN Lat (ms) | Mean Wall (ms) | ECE* (95% CI, bins/excl) | Brier* (95% CI) |",
        "|---|---:|---|---|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for m, mm in mode_metrics.items():
        cal = mm["calibration"]
        n_bins = len(cal.get("bins", []))
        excl = cal.get("n_abstained_excluded", 0)
        bci = mm.get("behavioural_accuracy_ci95", {})
        bci_s = (
            f"[{bci['ci_low']:.2f},{bci['ci_high']:.2f}]"
            if bci.get("ci_low") is not None
            else "N/A"
        )
        eci = cal.get("ece_ci95", {})
        eci_s = (
            f"[{eci['ci_low']:.2f},{eci['ci_high']:.2f}]"
            if eci.get("ci_low") is not None
            else "N/A"
        )
        bri = cal.get("brier_ci95", {})
        bri_s = (
            f"[{bri['ci_low']:.2f},{bri['ci_high']:.2f}]"
            if bri.get("ci_low") is not None
            else "N/A"
        )
        ece_s = (
            f"{cal['ece']:.3f} ({eci_s}, {n_bins}b/{excl}e)"
            if cal["ece"] is not None
            else f"N/A (0b/{excl}e)"
        )
        br_s = f"{cal['brier']:.3f} ({bri_s})" if cal["brier"] is not None else "N/A"
        re_s = (
            f"{mm['routing_efficiency']:.3f}" if mm.get("routing_efficiency") is not None else "N/A"
        )
        lines.append(
            f"| {m} | {mm['n_completed']} | {mm['behavioural_accuracy']['display']} {bci_s} | "
            f"{mm['coverage']['display']} | {mm['selective_accuracy']['display']} | "
            f"{mm['selective_risk']['display']} | {mm['abstention_precision']['display']} | "
            f"{mm['abstention_recall']['display']} | {mm['verifier_catch_rate']['display']} | "
            f"{mm['verifier_false_alarm_rate']['display']} | {mm['unverified_count']} | "
            f"{mm['escalation_rate']['display']} | "
            f"{mm['mean_cost_units']:.3f} / {mm['median_cost_units']:.3f} / {mm['p95_cost_units']:.3f} | "
            f"{re_s} | "
            f"{mm['mean_cache_neutral_latency_ms']:.1f} / {mm['median_cache_neutral_latency_ms']:.1f} / {mm['p95_cache_neutral_latency_ms']:.1f} | "
            f"{mm['mean_wall_clock_latency_ms']:.1f} | {ece_s} | {br_s} |"
        )
    lines.extend(
        [
            "",
            "*ECE and Brier exclude abstentions (Section 8 / 12AV); format shows `(nonempty_bins / abstentions_excluded)`. `adaptive_tuned`: **SKIPPED** (no feasible policy on validation). `adaptive_trained`: **SKIPPED** (no trusted trained artifact; optional SHOULD learner deferred).",
            "",
            "## Subgroup Breakdown & Tier Distribution (`adaptive_cold`, showing subgroup `n`)",
            "",
            "| Category | n | Beh. Acc | Mean Cost Units | Tiers (S / M / L) |",
            "|---|---:|---|---:|---|",
        ]
    )
    if "adaptive_cold" in mode_metrics:
        td = mode_metrics["adaptive_cold"]["tier_distribution_by_category"]
        for cat, sg in mode_metrics["adaptive_cold"]["subgroups"].items():
            t = td.get(cat, {"S": 0, "M": 0, "L": 0})
            lines.append(
                f"| {cat} | {sg['n']} | {sg['behavioural_accuracy']['display']} | {sg['mean_cost_units']:.3f} | {t['S']} / {t['M']} / {t['L']} |"
            )

    if paired_vs_baselines:
        lines.extend(
            [
                "",
                "## Paired Group-Level Bootstrap (`adaptive_cold` minus baseline)",
                "",
                "| Baseline | Independent Groups | Beh. Acc Diff | 95% CI |",
                "|---|---:|---:|---|",
            ]
        )
        for bmode, pb in paired_vs_baselines.items():
            lines.append(
                f"| {bmode} | {pb.get('n_groups')} | {pb.get('diff_mean')} | [{pb.get('ci_low')}, {pb.get('ci_high')}] |"
            )

    (out_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

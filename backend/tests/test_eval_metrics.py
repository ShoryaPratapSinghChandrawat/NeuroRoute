"""Tests for Phase 3A Milestone 6: Section 8 / 12AV metrics and N/A zero-denominator handling."""

from __future__ import annotations

from neuroroute.eval.metrics import compute_mode_metrics, paired_group_bootstrap


def test_metrics_exact_definitions_and_zero_denominator_na() -> None:
    rows = [
        {
            "id": "1",
            "group_id": "g1",
            "category": "A",
            "completed": True,
            "should_abstain": False,
            "abstained": False,
            "outcome": "correct_answer",
            "correct": True,
            "confidence": 0.90,
            "cost_units": 1.0,
            "cache_neutral_latency_ms": 100.0,
            "wall_clock_latency_ms": 10.0,
            "verifier_ran": False,
            "verifier_flagged": False,
            "escalated": False,
            "final_tier": "S",
        },
        {
            "id": "2",
            "group_id": "g2",
            "category": "E",
            "completed": True,
            "should_abstain": True,
            "abstained": True,
            "outcome": "appropriate_abstention",
            "correct": None,
            "confidence": 0.40,
            "cost_units": 2.0,
            "cache_neutral_latency_ms": 200.0,
            "wall_clock_latency_ms": 20.0,
            "verifier_ran": True,
            "verifier_flagged": True,
            "escalated": True,
            "final_tier": "L",
        },
    ]
    m = compute_mode_metrics(rows)
    assert m["behavioural_accuracy"]["value"] == 1.0
    assert m["coverage"]["value"] == 0.5
    assert m["selective_accuracy"]["value"] == 1.0
    assert m["selective_risk"]["value"] == 0.0
    assert m["abstention_precision"]["value"] == 1.0
    assert m["abstention_recall"]["value"] == 1.0
    # Verifier false-alarm rate has 0 good verified rows -> N/A (0/0), never 0
    assert m["verifier_false_alarm_rate"]["value"] is None
    assert "N/A" in m["verifier_false_alarm_rate"]["display"]
    # ECE & Brier exclude abstentions -> n_answered == 1
    assert m["calibration"]["n_answered"] == 1

    pb = paired_group_bootstrap(rows, rows, lambda rs: 1.0 if rs else None, n_boot=50)
    assert pb["n_groups"] == 2
    assert pb["diff_mean"] == 0.0

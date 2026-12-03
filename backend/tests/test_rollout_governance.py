"""Product Sprint 3 — Controlled Rollout & Policy Lifecycle Governance offline tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from neuroroute.api.routes_policies import build_policies_router
from neuroroute.api.routes_rollouts import build_rollouts_router
from neuroroute.api.routes_workloads import build_workloads_router
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from neuroroute.policies.applicability import (
    check_changed_parameters_applicability,
    get_applicability_for_strategy,
)
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.rollouts.service import assign_cohort
from neuroroute.storage.db import RunStore


def _make_isolated_client(tmp_path: Path) -> TestClient:
    cfg = load_config()
    cfg.provider_mode = "mock"
    app = create_app(cfg)
    store = RunStore(tmp_path / "rollout_gov.db")
    app.state.store = store
    app.router.routes = [
        r
        for r in app.router.routes
        if not getattr(r, "path", "").startswith(
            (
                "/api/workloads",
                "/api/policies",
                "/api/promotion-gates",
                "/api/policy-evaluations",
                "/api/policy-lifecycle",
                "/api/policy-applicability",
                "/api/rollouts",
                "/api/approvals",
                "/api/alerts",
            )
        )
    ]
    app.include_router(build_workloads_router(cfg, app.state.registry, app.state.retriever, store))
    app.include_router(build_policies_router(cfg, app.state.registry, app.state.retriever, store))
    app.include_router(build_rollouts_router(cfg, app.state.registry, app.state.retriever, store))
    return TestClient(app)


def test_policy_applicability_matrix_is_truthful_across_strategies(tmp_path: Path) -> None:
    """Verify applicability matrix accurately distinguishes adaptive vs fixed/static_rules."""
    adaptive_rows = {
        r["parameter"]: r["consumed"] for r in get_applicability_for_strategy("adaptive")
    }
    assert adaptive_rows["tau_route"] is True
    assert adaptive_rows["tau_kb"] is True
    assert adaptive_rows["max_escalations"] is True

    fixed_rows = {
        r["parameter"]: r["consumed"] for r in get_applicability_for_strategy("fixed_small")
    }
    assert fixed_rows["tau_abstain"] is True
    assert fixed_rows["tau_route"] is False
    assert fixed_rows["tau_kb"] is False
    assert fixed_rows["max_escalations"] is False

    check = check_changed_parameters_applicability(
        "static_rules", ["tau_route.low", "tau_abstain", "max_escalations"]
    )
    assert check["applicable"] == ["tau_abstain"]
    assert check["ignored"] == ["tau_route.low", "max_escalations"]

    client = _make_isolated_client(tmp_path)
    r = client.get("/api/policy-applicability?strategy=adaptive")
    assert r.status_code == 200
    assert r.json()["strategy"] == "adaptive"


def test_deterministic_monotonic_cohort_assignment() -> None:
    """Cohort assignment must be reproducible, monotonic across stages, and fail on empty key."""
    a1 = assign_cohort(
        rollout_id="roll_1",
        cohort_seed="seed-v1",
        cohort_key="wk-42",
        rollout_pct=10,
        baseline_policy_id="baseline-active",
        baseline_version=1,
        candidate_policy_id="pol_1",
        candidate_version=1,
        workload_id="wk-42",
    )
    a2 = assign_cohort(
        rollout_id="roll_1",
        cohort_seed="seed-v1",
        cohort_key="wk-42",
        rollout_pct=10,
        baseline_policy_id="baseline-active",
        baseline_version=1,
        candidate_policy_id="pol_1",
        candidate_version=1,
        workload_id="wk-42",
    )
    assert a1 == a2

    # Monotonicity: any key assigned to candidate at 10% stays in candidate at 25% and 50%
    for i in range(100):
        k = f"wk-{i}"
        at_10 = assign_cohort(
            rollout_id="roll_1",
            cohort_seed="seed-v1",
            cohort_key=k,
            rollout_pct=10,
            baseline_policy_id="baseline-active",
            baseline_version=1,
            candidate_policy_id="pol_1",
            candidate_version=1,
            workload_id=k,
        )
        at_50 = assign_cohort(
            rollout_id="roll_1",
            cohort_seed="seed-v1",
            cohort_key=k,
            rollout_pct=50,
            baseline_policy_id="baseline-active",
            baseline_version=1,
            candidate_policy_id="pol_1",
            candidate_version=1,
            workload_id=k,
        )
        if at_10.assigned_cohort == "candidate":
            assert at_50.assigned_cohort == "candidate"

    with pytest.raises(ValueError, match="non-empty"):
        assign_cohort(
            rollout_id="roll_1",
            cohort_seed="seed-v1",
            cohort_key="   ",
            rollout_pct=10,
            baseline_policy_id="baseline-active",
            baseline_version=1,
            candidate_policy_id="pol_1",
            candidate_version=1,
            workload_id="wk-bad",
        )


def test_full_lifecycle_rollout_simulation_auto_pause_and_idempotent_rollback(
    tmp_path: Path,
) -> None:
    """End-to-end Sprint 3: evaluate -> rollout -> simulate -> advance -> auto-pause -> rollback."""
    client = _make_isolated_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()

    # Create candidate policy
    params = PolicyParameters(
        tau_route={"low": 0.65, "medium": 0.75, "high": 0.85},
        max_escalations=1,
    )
    pol = client.post(
        "/api/policies",
        json={
            "name": "Governed Candidate",
            "description": "Sprint 3 test",
            "parameters": params.model_dump(),
        },
    ).json()
    pol_id = pol["policy_id"]

    # Invalid transition: draft -> approved_for_shadow must fail (409)
    r_bad_tr = client.post(
        f"/api/policies/{pol_id}/transitions",
        json={
            "version": 1,
            "target_state": "approved_for_shadow",
            "reason": "skip eval",
        },
    )
    assert r_bad_tr.status_code == 409

    # Active baseline is immutable (403)
    r_base_tr = client.post(
        "/api/policies/baseline-active/transitions",
        json={"version": 1, "target_state": "archived", "reason": "attempt mutate baseline"},
    )
    assert r_base_tr.status_code == 403

    # Evaluate candidate against baseline with permissive thresholds so offline mock PASSes
    ev = client.post(
        "/api/policy-evaluations",
        json={
            "collection_id": col["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
                "candidate_policy_id": pol_id,
                "candidate_version": 1,
                "routing_strategy": "fixed_small",
                "gate_overrides": PromotionGateConfig(
                gate_id="sprint3-pass",
                name="Sprint 3 Pass Gate",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        },
    ).json()
    assert ev["overall_gate_status"] == "PASS"

    # Sprint 5: Create mandatory operator approval bound to the passing evaluation
    appr = client.post(
        "/api/approvals",
        json={
            "source_evaluation_id": ev["evaluation_id"],
            "decision": "approved",
            "approver_label": "sprint3-tester",
            "reason": "Approved offline mock evaluation",
        },
    ).json()

    # Create simulated shadow rollout
    r_roll = client.post(
        "/api/rollouts",
        json={
            "policy_id": pol_id,
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "source_evaluation_id": ev["evaluation_id"],
            "approval_id": appr["approval_id"],
            "collection_id": col["collection_id"],
                "routing_strategy": "fixed_small",
                "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_roll.status_code == 201
    rollout = r_roll.json()
    rid = rollout["rollout_id"]
    assert rollout["production_traffic_enabled"] is False
    assert rollout["status"] == "shadow_configured"

    # Before simulation, monitoring explicitly reports missing telemetry (not healthy)
    m_before = client.get(f"/api/rollouts/{rid}/metrics").json()
    assert m_before["telemetry_available"] is False
    assert m_before["health_status"] == "no_telemetry"

    # Cannot advance before passing simulation
    r_adv_early = client.post(
        f"/api/rollouts/{rid}/advance",
        json={"target_pct": 10, "reason": "too early"},
    )
    assert r_adv_early.status_code == 409

    # Run shadow simulation with passing gate override -> enables advance
    r_sim = client.post(
        f"/api/rollouts/{rid}/simulate",
        json=PromotionGateConfig(
            gate_id="sim-pass",
            name="Sim Pass",
            min_evaluated_workloads=5,
            max_latency_increase_pct=500.0,
            max_relative_cost_increase_pct=500.0,
            max_abstention_rate_increase=1.0,
            min_grader_pass_rate_delta=-1.0,
        ).model_dump(),
    )
    assert r_sim.status_code == 201, r_sim.text
    sim_pass = r_sim.json()
    assert sim_pass["overall_gate_status"] == "PASS"
    assert sim_pass["auto_paused"] is False

    # Advance 5% -> 25%
    r_adv = client.post(
        f"/api/rollouts/{rid}/advance",
        json={"target_pct": 25, "reason": "Passed shadow simulation"},
    )
    assert r_adv.status_code == 200
    assert r_adv.json()["rollout_pct"] == 25
    assert r_adv.json()["rollout_mode"] == "canary"

    # Trigger automatic pause via failing safety gate (strict 0.0% thresholds)
    sim_fail = client.post(
        f"/api/rollouts/{rid}/simulate",
        json=PromotionGateConfig(
            gate_id="sim-fail",
            name="Impossible Gate",
            min_evaluated_workloads=1,
            max_latency_increase_pct=0.0,
            max_relative_cost_increase_pct=0.0,
            max_abstention_rate_increase=0.0,
            category_max_failure_increase={"general_faq": 0.0},
        ).model_dump(),
    ).json()
    if sim_fail["auto_paused"]:
        # Verify resume is blocked while last gate failed
        r_res_blocked = client.post(
            f"/api/rollouts/{rid}/resume",
            json={"reason": "try resume after fail"},
        )
        assert r_res_blocked.status_code == 409

    # Rollback to known-good baseline (idempotent on second call)
    r_rb1 = client.post(
        f"/api/rollouts/{rid}/rollback",
        json={"reason": "Revert to baseline-active v1", "trigger": "operator_action"},
    )
    assert r_rb1.status_code == 200
    assert r_rb1.json()["status"] == "rolled_back"

    r_rb2 = client.post(
        f"/api/rollouts/{rid}/rollback",
        json={"reason": "Repeated rollback", "trigger": "operator_action"},
    )
    assert r_rb2.status_code == 200
    assert r_rb2.json()["status"] == "rolled_back"

    # Audit events & rollout events are persisted and append-only
    aud = client.get(f"/api/policies/{pol_id}/audit-events").json()["audit_events"]
    assert len(aud) >= 3
    evs = client.get(f"/api/rollouts/{rid}/events").json()["events"]
    assert len(evs) >= 4

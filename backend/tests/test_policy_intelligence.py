"""Product Sprint 2 — Policy Intelligence & Promotion Gates offline tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from neuroroute.api.routes_policies import build_policies_router
from neuroroute.api.routes_workloads import build_workloads_router
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from neuroroute.policies.engine import (
    apply_policy_to_config,
    evaluate_promotion_gates,
)
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.storage.db import RunStore
from neuroroute.workloads.schemas import ReplayCandidateSummary


def _make_isolated_client(tmp_path: Path) -> TestClient:
    cfg = load_config()
    cfg.provider_mode = "mock"
    app = create_app(cfg)
    store = RunStore(tmp_path / "policy_intel.db")
    app.state.store = store
    app.router.routes = [
        r
        for r in app.router.routes
        if not getattr(r, "path", "").startswith(
            ("/api/workloads", "/api/policies", "/api/promotion-gates", "/api/policy-evaluations")
        )
    ]
    app.include_router(build_workloads_router(cfg, app.state.registry, app.state.retriever, store))
    app.include_router(build_policies_router(cfg, app.state.registry, app.state.retriever, store))
    return TestClient(app)


def test_sprint1_corrections_distinct_modes_and_multiturn_fidelity(tmp_path: Path) -> None:
    """Correction A (multi-turn fidelity label) & Correction B (>=2 distinct candidate_modes)."""
    client = _make_isolated_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()
    col_id = col["collection_id"]

    # Correction B: 1 mode or duplicate modes must be rejected with 422
    r_one = client.post(
        "/api/workloads/replays",
        json={"collection_id": col_id, "candidate_modes": ["adaptive"]},
    )
    assert r_one.status_code == 422

    r_dup = client.post(
        "/api/workloads/replays",
        json={"collection_id": col_id, "candidate_modes": ["adaptive", "adaptive"]},
    )
    assert r_dup.status_code == 422

    # Valid >=2 distinct modes succeeds and honestly labels multi-turn flattening
    r_ok = client.post(
        "/api/workloads/replays",
        json={"collection_id": col_id, "candidate_modes": ["adaptive", "fixed_small"]},
    )
    assert r_ok.status_code == 201
    outcomes = r_ok.json()["outcomes"]
    mt = [o for o in outcomes if o["workload_id"] == "sample-multiturn-06"]
    assert len(mt) == 2
    assert all(o["message_count"] == 3 for o in mt)
    assert all(o["input_fidelity"] == "flattened_role_prefixed_multi_turn" for o in mt)


def test_policy_crud_versioning_cloning_and_unsupported_field_rejection(tmp_path: Path) -> None:
    """Policy creation, immutable versions, cloning, baseline protection, strict validation."""
    client = _make_isolated_client(tmp_path)

    # Active baseline exists automatically
    r_list = client.get("/api/policies")
    assert r_list.status_code == 200
    assert any(p["policy_id"] == "baseline-active" for p in r_list.json()["policies"])

    # Unsupported parameter must be rejected (extra='forbid')
    r_bad = client.post(
        "/api/policies",
        json={
            "name": "Invalid Policy",
            "parameters": {"fake_magic_knob": 999},
        },
    )
    assert r_bad.status_code == 422

    # Non-monotonic risk thresholds rejected
    r_bad_risk = client.post(
        "/api/policies",
        json={
            "name": "Bad Risk Order",
            "parameters": {"tau_route": {"low": 0.9, "medium": 0.5, "high": 0.8}},
        },
    )
    assert r_bad_risk.status_code == 422

    # Clone baseline into draft policy
    r_clone = client.post(
        "/api/policies/baseline-active/clone",
        json={"name": "Aggressive Small-Tier Draft"},
    )
    assert r_clone.status_code == 201
    pol = r_clone.json()
    pol_id = pol["policy_id"]
    assert pol["latest_version"] == 1
    assert pol["is_baseline"] is False

    # Cannot mutate active baseline directly
    r_mut_base = client.post(
        "/api/policies/baseline-active/versions",
        json={"parameters": PolicyParameters().model_dump()},
    )
    assert r_mut_base.status_code == 403

    # Create immutable v2 with altered routing thresholds
    p2 = PolicyParameters(
        tau_route={"low": 0.10, "medium": 0.20, "high": 0.30},
        tau_accept={"low": 0.50, "medium": 0.60, "high": 0.70},
        max_escalations=0,
    )
    r_v2 = client.post(
        f"/api/policies/{pol_id}/versions",
        json={"description": "Lower routing thresholds", "parameters": p2.model_dump()},
    )
    assert r_v2.status_code == 201
    v2 = r_v2.json()
    assert v2["version"] == 2
    assert v2["parent_version"] == 1
    assert v2["content_sha256"] != pol["latest_hash"]

    # Policy definition diff
    r_diff = client.post(
        "/api/policies/compare",
        json={
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": pol_id,
            "candidate_version": 2,
        },
    )
    assert r_diff.status_code == 200
    assert r_diff.json()["changed_count"] >= 4


def test_policy_evaluation_end_to_end_and_isolation(tmp_path: Path) -> None:
    """Candidate policy actually alters isolated routing config, evaluates, persists & reloads."""
    client = _make_isolated_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()

    # Verify apply_policy_to_config never mutates base_config or security settings
    base_cfg = load_config()
    orig_tau_low = base_cfg.policy.tau_route["low"]
    cand_params = PolicyParameters(
        tau_route={"low": 0.10, "medium": 0.20, "high": 0.30},
        max_escalations=0,
    )
    isolated_cfg = apply_policy_to_config(base_cfg, cand_params)
    assert isolated_cfg.policy.tau_route["low"] == 0.10
    assert base_cfg.policy.tau_route["low"] == orig_tau_low
    assert isolated_cfg.policy.allow_paid_providers is False

    # Create candidate policy via API
    r_pol = client.post(
        "/api/policies",
        json={
            "name": "Low-Threshold Cost Saver",
            "description": "Lower tau_route and disable escalations",
            "parameters": cand_params.model_dump(),
        },
    )
    assert r_pol.status_code == 201
    cand_id = r_pol.json()["policy_id"]

    # Run side-by-side policy evaluation
    r_eval = client.post(
        "/api/policy-evaluations",
        json={
            "collection_id": col["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": cand_id,
            "candidate_version": 1,
            "routing_strategy": "adaptive",
        },
    )
    assert r_eval.status_code == 201
    ev = r_eval.json()
    assert ev["execution_kind"] == "simulated_mock"
    assert ev["workload_count"] == 6
    assert len(ev["baseline_outcomes"]) == 6
    assert len(ev["candidate_outcomes"]) == 6
    assert len(ev["metric_deltas"]) >= 10
    assert len(ev["gate_results"]) >= 5
    assert ev["overall_gate_status"] in ("PASS", "FAIL", "INSUFFICIENT_DATA", "BLOCKED")
    assert "simulated mock" in " ".join(ev["recommendation_report"]["unknowns_and_caveats"]).lower()

    # Evaluated candidate version is now marked 'evaluated' and cannot be deleted
    r_del = client.delete(f"/api/policies/{cand_id}")
    assert r_del.status_code == 409

    # Revisit historical evaluation after refresh
    r_hist = client.get("/api/policy-evaluations")
    assert r_hist.status_code == 200
    assert any(
        item["evaluation_id"] == ev["evaluation_id"] for item in r_hist.json()["evaluations"]
    )

    r_get = client.get(f"/api/policy-evaluations/{ev['evaluation_id']}")
    assert r_get.status_code == 200
    assert r_get.json()["evaluation_id"] == ev["evaluation_id"]


@pytest.mark.parametrize(
    ("cand_overrides", "gate_overrides", "expected_status"),
    [
        # PASS: meets all thresholds with sufficient data
        ({}, {"min_evaluated_workloads": 5}, "PASS"),
        # FAIL: failure rate increased beyond 0%
        ({"succeeded": 4, "failed": 2}, {"min_evaluated_workloads": 5}, "FAIL"),
        # INSUFFICIENT_DATA: fewer workloads than min_evaluated_workloads
        (
            {"total_workloads": 2, "succeeded": 2, "abstention_count": 0},
            {"min_evaluated_workloads": 10},
            "INSUFFICIENT_DATA",
        ),
        # INSUFFICIENT_DATA: quality gate required but 0 graded workloads
        (
            {"graded_count": 0, "passed_count": 0, "pass_rate": None},
            {"require_graded_quality_gate": True, "min_graded_workloads": 2},
            "INSUFFICIENT_DATA",
        ),
        # BLOCKED: candidate completed 0 workloads and failed all
        ({"succeeded": 0, "failed": 6}, {"min_evaluated_workloads": 5}, "BLOCKED"),
    ],
)
def test_promotion_gate_outcomes_pass_fail_insufficient_blocked(
    cand_overrides: dict[str, Any],
    gate_overrides: dict[str, Any],
    expected_status: str,
) -> None:
    """Verify PASS, FAIL, INSUFFICIENT_DATA, and BLOCKED promotion gate semantics."""
    base = ReplayCandidateSummary(
        candidate_mode="adaptive",
        execution_kind="simulated_mock",
        total_workloads=6,
        succeeded=6,
        failed=0,
        mean_latency_ms=10.0,
        median_latency_ms=10.0,
        total_tokens_in=200,
        total_tokens_out=100,
        total_relative_cost_units=1.0,
        mean_relative_cost_units=0.166,
        abstention_count=1,
        escalation_count=1,
        fallback_count=0,
        graded_count=3,
        passed_count=3,
        pass_rate=1.0,
    )
    cand_data = base.model_dump()
    cand_data.update(cand_overrides)
    cand = ReplayCandidateSummary.model_validate(cand_data)
    gate = PromotionGateConfig(**gate_overrides)
    status, _results = evaluate_promotion_gates(gate, base, cand, [])
    assert status == expected_status

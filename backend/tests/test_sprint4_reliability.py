"""Sprint 4 backend tests: reliability, approvals, async jobs, telemetry & alerts."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from neuroroute.core.config import load_config
from neuroroute.jobs.worker import EvaluationJobManager
from neuroroute.main import create_app
from neuroroute.policies.engine import compute_category_comparisons, evaluate_promotion_gates
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.storage.db import RunStore
from neuroroute.workloads.schemas import ReplayCandidateSummary, ReplayItemOutcome


def _make_client(tmp_path: Path, provider_mode: str = "mock") -> TestClient:
    cfg = load_config()
    cfg = cfg.model_copy(
        update={
            "provider_mode": provider_mode,
            "sqlite_path": str(tmp_path / "sprint4.db"),
        }
    )
    return TestClient(create_app(cfg))


def test_canary_cohort_and_metric_semantics() -> None:
    """Missing categories -> insufficient_evidence; empty -> INSUFFICIENT_DATA; per-item cost."""
    b_out = [
        ReplayItemOutcome(
            workload_id="r1",
            category="code",
            candidate_mode="fixed_small",
            provider_mode="mock",
            execution_kind="simulated_mock",
            status="completed",
            latency_ms=10.0,
            relative_cost_units=1.0,
            abstained=False,
            grader_passed=True,
        ),
        ReplayItemOutcome(
            workload_id="r2",
            category="math",
            candidate_mode="fixed_small",
            provider_mode="mock",
            execution_kind="simulated_mock",
            status="completed",
            latency_ms=10.0,
            relative_cost_units=1.0,
            abstained=False,
            grader_passed=True,
        ),
    ]
    c_out = [
        ReplayItemOutcome(
            workload_id="r1",
            category="code",
            candidate_mode="fixed_small",
            provider_mode="mock",
            execution_kind="simulated_mock",
            status="completed",
            latency_ms=10.0,
            relative_cost_units=1.0,
            abstained=False,
            grader_passed=True,
        ),
    ]
    comps = {c.category: c for c in compute_category_comparisons(b_out, c_out)}
    assert comps["math"].status == "insufficient_evidence"
    assert comps["code"].status == "unchanged"

    # Empty cohort -> INSUFFICIENT_DATA (not BLOCKED)
    empty_sum = ReplayCandidateSummary(
        candidate_mode="fixed_small",
        execution_kind="simulated_mock",
        total_workloads=0,
        succeeded=0,
        failed=0,
    )
    non_empty = ReplayCandidateSummary(
        candidate_mode="fixed_small",
        execution_kind="simulated_mock",
        total_workloads=10,
        succeeded=10,
        failed=0,
        mean_latency_ms=10.0,
        total_relative_cost_units=10.0,
        mean_relative_cost_units=1.0,
    )
    gate = PromotionGateConfig(gate_id="g1", name="g1", min_evaluated_workloads=5)
    overall, _ = evaluate_promotion_gates(gate, non_empty, empty_sum, [])
    assert overall == "INSUFFICIENT_DATA"

    # Execution failure -> BLOCKED
    failed_sum = ReplayCandidateSummary(
        candidate_mode="fixed_small",
        execution_kind="simulated_mock",
        total_workloads=5,
        succeeded=0,
        failed=5,
    )
    overall_blocked, _ = evaluate_promotion_gates(gate, non_empty, failed_sum, [])
    assert overall_blocked == "BLOCKED"

    # Normalized per-workload cost when cohort sizes differ (10 vs 2 items, same 1.0/item)
    small_cand = ReplayCandidateSummary(
        candidate_mode="fixed_small",
        execution_kind="simulated_mock",
        total_workloads=2,
        succeeded=2,
        failed=0,
        mean_latency_ms=10.0,
        total_relative_cost_units=2.0,
        mean_relative_cost_units=1.0,
    )
    gate_small = PromotionGateConfig(
        gate_id="g2", name="g2", min_evaluated_workloads=1, max_relative_cost_increase_pct=5.0
    )
    overall_norm, results_norm = evaluate_promotion_gates(gate_small, non_empty, small_cand, [])
    assert overall_norm == "PASS"
    cost_gate = next(r for r in results_norm if "cost" in r.gate_name)
    assert cost_gate.actual_delta == "+0.0%"


def test_operator_approval_binding_and_revocation(tmp_path: Path) -> None:
    """Operator approvals bind to source evaluation; revoked approvals block rollout creation."""
    client = _make_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()
    pol = client.post(
        "/api/policies",
        json={
            "name": "Sprint4 Candidate",
            "description": "Approval test",
            "parameters": PolicyParameters(max_escalations=1).model_dump(),
        },
    ).json()
    pol_id = pol["policy_id"]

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
                gate_id="s4-pass",
                name="S4 Pass",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        },
    ).json()
    assert ev["overall_gate_status"] == "PASS"

    # Create operator approval
    appr = client.post(
        "/api/approvals",
        json={
            "source_evaluation_id": ev["evaluation_id"],
            "decision": "approved",
            "approver_label": "alice",
            "reason": "Verified offline mock metrics.",
        },
    )
    assert appr.status_code == 200
    appr_data = appr.json()
    assert appr_data["identity_verification_mode"] == "local_operator_self_assertion"
    appr_id = appr_data["approval_id"]

    # Rollout with mismatched strategy is rejected (409)
    r_mismatch = client.post(
        "/api/rollouts",
        json={
            "policy_id": pol_id,
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "source_evaluation_id": ev["evaluation_id"],
            "approval_id": appr_id,
            "collection_id": col["collection_id"],
            "routing_strategy": "adaptive",
            "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_mismatch.status_code == 409

    # Rollout with matching strategy & valid approval succeeds
    r_ok = client.post(
        "/api/rollouts",
        json={
            "policy_id": pol_id,
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "source_evaluation_id": ev["evaluation_id"],
            "approval_id": appr_id,
            "collection_id": col["collection_id"],
            "routing_strategy": "fixed_small",
            "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_ok.status_code == 201
    assert r_ok.json()["approval_id"] == appr_id

    # Revoke approval -> subsequent rollout creation using revoked approval fails (409)
    r_rev = client.post(
        f"/api/approvals/{appr_id}/revoke",
        json={"actor_label": "alice", "reason": "Found edge case"},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["decision"] == "revoked"

    r_after_rev = client.post(
        "/api/rollouts",
        json={
            "policy_id": pol_id,
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "source_evaluation_id": ev["evaluation_id"],
            "approval_id": appr_id,
            "collection_id": col["collection_id"],
            "routing_strategy": "fixed_small",
            "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_after_rev.status_code == 409


def test_async_evaluation_jobs_idempotency_cancel_and_recovery(tmp_path: Path) -> None:
    """HTTP 202 submission, idempotency, cancellation, and restart recovery."""
    client = _make_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()
    pol = client.post(
        "/api/policies",
        json={
            "name": "Job Candidate",
            "description": "Async job test",
            "parameters": PolicyParameters(max_escalations=1).model_dump(),
        },
    ).json()
    valid_payload = {
        "collection_id": col["collection_id"],
        "baseline_policy_id": "baseline-active",
        "baseline_version": 1,
        "candidate_policy_id": pol["policy_id"],
        "candidate_version": 1,
        "routing_strategy": "fixed_small",
    }
    r1 = client.post(
        "/api/jobs/evaluations",
        json={
            "job_type": "policy_evaluation",
            "payload": valid_payload,
            "idempotency_key": "idem-key-1",
        },
    )
    assert r1.status_code == 202
    job_id = r1.json()["job_id"]

    # Idempotency returns same job
    r2 = client.post(
        "/api/jobs/evaluations",
        json={
            "job_type": "policy_evaluation",
            "payload": valid_payload,
            "idempotency_key": "idem-key-1",
        },
    )
    assert r2.status_code == 202
    assert r2.json()["job_id"] == job_id

    # Cancel queued job
    r_cancel = client.post(f"/api/jobs/{job_id}/cancel", json={"actor": "bob", "reason": "stop"})
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "cancelled"

    # Restart recovery marks running jobs as interrupted
    store = RunStore(tmp_path / "sprint4.db")
    store.create_evaluation_job(
        {
            "job_id": "job_stale_running",
            "job_type": "policy_evaluation",
            "idempotency_key": None,
            "status": "running",
            "progress_pct": 40,
            "current_stage": "running",
            "attempt_count": 1,
            "execution_kind": "simulated_mock",
            "payload": {},
            "result_ref": None,
            "error_message": None,
            "created_at": "2026-01-01T00:00:00+00:00",
            "started_at": "2026-01-01T00:00:01+00:00",
            "completed_at": None,
        }
    )
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(tmp_path / "sprint4.db")}
    )
    recovered = EvaluationJobManager(cfg, None, None, store).recover_interrupted_jobs()  # type: ignore[arg-type]
    assert recovered == 1
    stale = store.get_evaluation_job("job_stale_running")
    assert stale is not None and stale["status"] == "interrupted"


def test_telemetry_snapshots_and_deterministic_regression_alerts(tmp_path: Path) -> None:
    """Simulations record append-only telemetry snapshots and deduplicated regression alerts."""
    client = _make_client(tmp_path)
    col = client.post("/api/workloads/collections/sample").json()
    pol = client.post(
        "/api/policies",
        json={
            "name": "Telemetry Candidate",
            "description": "Telemetry test",
            "parameters": PolicyParameters(max_escalations=1).model_dump(),
        },
    ).json()
    pol_id = pol["policy_id"]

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
                gate_id="t-pass",
                name="T Pass",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        },
    ).json()
    appr = client.post(
        "/api/approvals",
        json={
            "source_evaluation_id": ev["evaluation_id"],
            "decision": "approved",
            "approver_label": "telemetry-tester",
            "reason": "Approved for telemetry test",
        },
    ).json()
    roll = client.post(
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
    ).json()
    rid = roll["rollout_id"]

    # Force a failing gate simulation to trigger auto-pause + regression alert
    sim = client.post(
        f"/api/rollouts/{rid}/simulate",
        json={
            "actor": "tester",
            "gate_overrides": PromotionGateConfig(
                gate_id="strict-fail",
                name="Strict Fail",
                min_evaluated_workloads=999,
                max_latency_increase_pct=0.0,
            ).model_dump(),
        },
    )
    assert sim.status_code == 201
    assert sim.json()["auto_paused"] is True

    # Historical telemetry snapshot recorded
    telem = client.get(f"/api/rollouts/{rid}/telemetry").json()
    assert len(telem["snapshots"]) == 1
    assert telem["snapshots"][0]["overall_gate_status"] == "FAIL"

    # Regression alert opened, can be acknowledged & resolved
    alerts = client.get(f"/api/alerts?rollout_id={rid}").json()["alerts"]
    assert len(alerts) >= 1
    aid = alerts[0]["alert_id"]
    assert alerts[0]["status"] == "open"

    ack = client.post(f"/api/alerts/{aid}/acknowledge", json={"actor": "ops", "note": "looking"})
    assert ack.status_code == 200
    assert ack.json()["status"] == "acknowledged"

    res = client.post(f"/api/alerts/{aid}/resolve", json={"actor": "ops", "note": "rolled back"})
    assert res.status_code == 200
    assert res.json()["status"] == "resolved"

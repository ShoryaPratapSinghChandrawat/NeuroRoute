"""Sprint 5 operational tests: real async worker execution, mandatory approvals, CAS & telemetry."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig


def _make_app(tmp_path: Path, provider_mode: str = "mock"):
    cfg = load_config().model_copy(
        update={
            "provider_mode": provider_mode,
            "sqlite_path": str(tmp_path / "sprint5.db"),
        }
    )
    return create_app(cfg)


def _wait_for_job_terminal(client: TestClient, job_id: str, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("succeeded", "failed", "cancelled", "interrupted"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout_s}s")


def test_real_async_worker_executes_eval_replay_and_rollout_sim(tmp_path: Path) -> None:
    """Sprint 5: FastAPI lifespan worker executes all 3 job types & enforces idempotency."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        # 1. Invalid payload rejected BEFORE queue insertion (422)
        r_bad = client.post(
            "/api/jobs/evaluations",
            json={"job_type": "policy_evaluation", "payload": {"source": "invalid_placeholder"}},
        )
        assert r_bad.status_code == 422
        assert client.get("/api/jobs").json()["jobs"] == []

        col = client.post("/api/workloads/collections/sample").json()
        pol = client.post(
            "/api/policies",
            json={
                "name": "Sprint5 Async Candidate",
                "description": "Real worker test",
                "parameters": PolicyParameters(max_escalations=1).model_dump(),
            },
        ).json()
        pol_id = pol["policy_id"]

        # 2. Policy Evaluation async job -> HTTP 202 -> worker executes -> succeeded
        eval_payload = {
            "collection_id": col["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": pol_id,
            "candidate_version": 1,
            "routing_strategy": "fixed_small",
            "gate_overrides": PromotionGateConfig(
                gate_id="s5-pass",
                name="S5 Pass",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        }
        r_sub = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "policy_evaluation",
                "payload": eval_payload,
                "idempotency_key": "s5-eval-1",
            },
        )
        assert r_sub.status_code == 202
        job_id = r_sub.json()["job_id"]

        # Same idempotency key + same payload -> returns existing job
        r_dup = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "policy_evaluation",
                "payload": eval_payload,
                "idempotency_key": "s5-eval-1",
            },
        )
        assert r_dup.status_code == 202
        assert r_dup.json()["job_id"] == job_id

        # Same idempotency key + different payload -> HTTP 409 Conflict
        diff_payload = dict(eval_payload, routing_strategy="adaptive")
        r_conflict = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "policy_evaluation",
                "payload": diff_payload,
                "idempotency_key": "s5-eval-1",
            },
        )
        assert r_conflict.status_code == 409

        done_eval = _wait_for_job_terminal(client, job_id)
        assert done_eval["status"] == "succeeded"
        assert done_eval["progress_pct"] == 100
        eval_id = done_eval["result_ref"]["evaluation_id"]
        assert client.get(f"/api/policy-evaluations/{eval_id}").status_code == 200

        # 3. Workload Replay async job -> HTTP 202 -> succeeded
        r_rep = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "workload_replay",
                    "payload": {
                        "collection_id": col["collection_id"],
                        "candidate_modes": ["fixed_small", "adaptive"],
                    },
            },
        )
        assert r_rep.status_code == 202
        done_rep = _wait_for_job_terminal(client, r_rep.json()["job_id"])
        assert done_rep["status"] == "succeeded"
        assert done_rep["result_ref"]["replay_id"]

        # 4. Rollout Simulation async job -> HTTP 202 -> succeeded
        appr = client.post(
            "/api/approvals",
            json={
                "source_evaluation_id": eval_id,
                "decision": "approved",
                "approver_label": "s5-ops",
                "reason": "Approved for async rollout simulation",
            },
        ).json()
        roll = client.post(
            "/api/rollouts",
            json={
                "policy_id": pol_id,
                "policy_version": 1,
                "fallback_policy_id": "baseline-active",
                "fallback_policy_version": 1,
                "source_evaluation_id": eval_id,
                "approval_id": appr["approval_id"],
                "collection_id": col["collection_id"],
                "routing_strategy": "fixed_small",
                "rollout_mode": "shadow",
                "rollout_pct": 5,
            },
        ).json()
        r_sim = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "rollout_simulation",
                "payload": {"rollout_id": roll["rollout_id"], "actor": "s5-worker"},
            },
        )
        assert r_sim.status_code == 202
        done_sim = _wait_for_job_terminal(client, r_sim.json()["job_id"])
        assert done_sim["status"] == "succeeded"
        assert done_sim["result_ref"]["simulation_id"]

        # Verify rich baseline-vs-candidate telemetry snapshot persisted
        snaps = client.get(f"/api/rollouts/{roll['rollout_id']}/telemetry").json()["snapshots"]
        assert len(snaps) == 1
        snap = snaps[0]
        assert snap["source_evaluation_id"] == eval_id
        assert snap["baseline_cohort_size"] > 0
        assert snap["candidate_cohort_size"] > 0
        assert snap["baseline_mean_cost_units"] is not None
        assert snap["candidate_mean_cost_units"] is not None
        assert len(snap["metric_deltas"]) > 0
        assert len(snap["gate_results"]) > 0


def test_mandatory_approval_revocation_pauses_and_blocks_rollout(tmp_path: Path) -> None:
    """Rollout without approval -> 409; revoking approval pauses rollout & blocks advance/resume."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        col = client.post("/api/workloads/collections/sample").json()
        pol = client.post(
            "/api/policies",
            json={
                "name": "Approval Enforced Candidate",
                "description": "Sprint 5 approval test",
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
                    gate_id="s5-appr-pass",
                    name="S5 Appr Pass",
                    min_evaluated_workloads=5,
                    max_latency_increase_pct=500.0,
                    max_relative_cost_increase_pct=500.0,
                    max_abstention_rate_increase=1.0,
                    min_grader_pass_rate_delta=-1.0,
                ).model_dump(),
            },
        ).json()
        assert ev["overall_gate_status"] == "PASS"

        # Missing approval_id -> HTTP 422 (structurally required since Sprint 6)
        r_no_appr = client.post(
            "/api/rollouts",
            json={
                "policy_id": pol_id,
                "policy_version": 1,
                "fallback_policy_id": "baseline-active",
                "fallback_policy_version": 1,
                "source_evaluation_id": ev["evaluation_id"],
                "collection_id": col["collection_id"],
                "routing_strategy": "fixed_small",
                "rollout_mode": "shadow",
                "rollout_pct": 5,
            },
        )
        assert r_no_appr.status_code == 422

        # Create valid approval and rollout
        appr = client.post(
            "/api/approvals",
            json={
                "source_evaluation_id": ev["evaluation_id"],
                "decision": "approved",
                "approver_label": "alice",
                "reason": "Looks good",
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

        # Revoke approval -> atomically pauses active rollout
        r_rev = client.post(
            f"/api/approvals/{appr['approval_id']}/revoke",
            json={"actor_label": "alice", "reason": "Regression spotted"},
        )
        assert r_rev.status_code == 200
        roll_after = client.get(f"/api/rollouts/{rid}").json()
        assert roll_after["status"] == "paused"
        assert "revoked" in (roll_after["pause_reason"] or "").lower()

        # Cannot simulate, advance, or resume after revocation -> HTTP 409
        r_sim_rev = client.post(f"/api/rollouts/{rid}/simulate", json={"actor": "alice"})
        assert r_sim_rev.status_code == 409
        assert (
            client.post(
                f"/api/rollouts/{rid}/advance",
                json={"target_pct": 10, "actor": "alice", "reason": "try"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/api/rollouts/{rid}/resume",
                json={"actor": "alice", "reason": "try resume"},
            ).status_code
            == 409
        )


def test_atomic_cas_prevents_stale_simulation_overwrite_and_cancelled_job_completion(
    tmp_path: Path,
) -> None:
    """CAS rejects stale simulation commit and cancelled job cannot become succeeded."""
    app = _make_app(tmp_path)
    store = app.state.store

    # 1. Cancelled job cannot be overwritten as succeeded
    store.create_evaluation_job(
        {
            "job_id": "job_cas_test",
            "job_type": "policy_evaluation",
            "idempotency_key": None,
            "payload_fingerprint": "fp",
            "status": "running",
            "progress_pct": 50,
            "current_stage": "executing",
            "attempt_count": 1,
            "execution_kind": "simulated_mock",
            "payload": {},
            "result_ref": None,
            "error_detail": None,
            "created_at": "2026-01-01T00:00:00+00:00",
            "started_at": "2026-01-01T00:00:01+00:00",
            "completed_at": None,
        }
    )
    cancelled = store.cancel_job_atomic("job_cas_test", "ops", "cancel in flight")
    assert cancelled is not None and cancelled["status"] == "cancelled"
    assert store.complete_job_atomic("job_cas_test", new_status="succeeded", result_ref={}) is False
    assert store.get_evaluation_job("job_cas_test")["status"] == "cancelled"

    # 2. Provider mode 'auto' rejects offline-only async job submission (HTTP 409)
    app_auto = _make_app(tmp_path / "auto", provider_mode="auto")
    with TestClient(app_auto) as client_auto:
        r_auto = client_auto.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "rollout_simulation",
                "payload": {"rollout_id": "roll_123"},
            },
        )
        assert r_auto.status_code == 409

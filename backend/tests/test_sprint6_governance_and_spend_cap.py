"""Sprint 6 deterministic tests:
1. Transactional approval enforcement & race conditions
2. Atomic idempotent job submission under concurrency
3. Graceful worker shutdown & retry hardening
4. Offline Spend-Cap Planner (all 10 cases)
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from neuroroute.core.config import load_config
from neuroroute.jobs.schemas import EvaluationJobSubmitRequest
from neuroroute.jobs.worker import EvaluationJobManager
from neuroroute.main import create_app
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.storage.db import RunStore


def _make_client(tmp_path: Path) -> tuple[TestClient, RunStore]:
    db_path = tmp_path / "sprint6.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    app = create_app(cfg)
    return TestClient(app), RunStore(db_path)


def _bootstrap_passing_eval_and_approval(client: TestClient) -> dict[str, str]:
    col_resp = client.post("/api/workloads/collections/sample")
    assert col_resp.status_code in (200, 201), col_resp.text
    col_id = col_resp.json()["collection_id"]

    pol_resp = client.post(
        "/api/policies",
        json={
            "name": "Sprint 6 Candidate",
            "description": "Sprint 6 test candidate",
            "parameters": PolicyParameters(max_escalations=1).model_dump(),
        },
    )
    assert pol_resp.status_code == 201, pol_resp.text
    pol_id = pol_resp.json()["policy_id"]

    ev_resp = client.post(
        "/api/policy-evaluations",
        json={
            "collection_id": col_id,
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": pol_id,
            "candidate_version": 1,
            "routing_strategy": "fixed_small",
            "gate_overrides": PromotionGateConfig(
                gate_id="s6-pass",
                name="S6 Pass",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        },
    )
    assert ev_resp.status_code in (200, 201), ev_resp.text
    ev_id = ev_resp.json()["evaluation_id"]
    assert ev_resp.json()["overall_gate_status"] == "PASS"

    appr_resp = client.post(
        "/api/approvals",
        json={
            "source_evaluation_id": ev_id,
            "decision": "approved",
            "reason": "Sprint 6 verified mock approval",
        },
    )
    assert appr_resp.status_code in (200, 201), appr_resp.text
    appr_id = appr_resp.json()["approval_id"]

    return {
        "collection_id": col_id,
        "policy_id": pol_id,
        "evaluation_id": ev_id,
        "approval_id": appr_id,
    }


# ---------------------------------------------------------------------------
# 1. Transactional Approval Enforcement & Race Conditions
# ---------------------------------------------------------------------------


def test_rollout_create_requires_approval_id_422_and_blocks_revoked_409(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    ctx = _bootstrap_passing_eval_and_approval(client)

    # Structurally missing approval_id -> 422
    r_missing = client.post(
        "/api/rollouts",
        json={
            "policy_id": ctx["policy_id"],
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "collection_id": ctx["collection_id"],
            "source_evaluation_id": ctx["evaluation_id"],
            "routing_strategy": "fixed_small",
            "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_missing.status_code == 422

    # Revoke approval, then attempt create -> 409
    r_rev = client.post(
        f"/api/approvals/{ctx['approval_id']}/revoke",
        json={"reason": "Revoked before rollout"},
    )
    assert r_rev.status_code == 200

    r_create = client.post(
        "/api/rollouts",
        json={
            "policy_id": ctx["policy_id"],
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "collection_id": ctx["collection_id"],
            "source_evaluation_id": ctx["evaluation_id"],
            "routing_strategy": "fixed_small",
            "approval_id": ctx["approval_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
        },
    )
    assert r_create.status_code == 409


def test_concurrent_create_vs_revoke_produces_consistent_state(tmp_path: Path) -> None:
    client, store = _make_client(tmp_path)
    ctx = _bootstrap_passing_eval_and_approval(client)

    def _do_create() -> int:
        r = client.post(
            "/api/rollouts",
            json={
                "policy_id": ctx["policy_id"],
                "policy_version": 1,
                "fallback_policy_id": "baseline-active",
                "fallback_policy_version": 1,
                "collection_id": ctx["collection_id"],
                "source_evaluation_id": ctx["evaluation_id"],
                "routing_strategy": "fixed_small",
                "approval_id": ctx["approval_id"],
                "rollout_mode": "shadow",
                "rollout_pct": 5,
            },
        )
        return r.status_code

    def _do_revoke() -> int:
        r = client.post(
            f"/api/approvals/{ctx['approval_id']}/revoke",
            json={"reason": "Concurrent revoke"},
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_create = pool.submit(_do_create)
        f_revoke = pool.submit(_do_revoke)
        create_code = f_create.result()
        revoke_code = f_revoke.result()

    assert revoke_code == 200
    assert create_code in (201, 409)
    rollouts = store.list_rollouts()
    if create_code == 409:
        # Revoke won: zero rollouts created
        assert len(rollouts) == 0
    else:
        # Create won: rollout MUST have been paused by revoke
        assert len(rollouts) == 1
        assert rollouts[0]["status"] == "paused"


def test_revoked_approval_blocks_resume_and_simulate_but_allows_rollback(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    ctx = _bootstrap_passing_eval_and_approval(client)

    r_create = client.post(
        "/api/rollouts",
        json={
            "policy_id": ctx["policy_id"],
            "policy_version": 1,
            "fallback_policy_id": "baseline-active",
            "fallback_policy_version": 1,
            "collection_id": ctx["collection_id"],
            "source_evaluation_id": ctx["evaluation_id"],
            "routing_strategy": "fixed_small",
            "approval_id": ctx["approval_id"],
            "rollout_mode": "canary",
            "rollout_pct": 5,
        },
    )
    assert r_create.status_code == 201, r_create.text
    rid = r_create.json()["rollout_id"]

    # Pause rollout manually first with an explicit pause reason
    r_pause = client.post(
        f"/api/rollouts/{rid}/pause",
        json={"actor": "s6-operator", "reason": "Manual maintenance hold"},
    )
    assert r_pause.status_code == 200

    # Revoke approval while already paused -> preserves pause_reason + adds event
    r_rev = client.post(
        f"/api/approvals/{ctx['approval_id']}/revoke",
        json={"reason": "Revoked during maintenance"},
    )
    assert r_rev.status_code == 200

    r_get = client.get(f"/api/rollouts/{rid}")
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "paused"
    assert r_get.json()["pause_reason"] == "Manual maintenance hold"

    events = client.get(f"/api/rollouts/{rid}/events").json()["events"]
    assert any(e["event_type"] == "approval_revoked_while_paused" for e in events)

    # Resume and simulate MUST fail with 409
    r_resume = client.post(
        f"/api/rollouts/{rid}/resume",
        json={"actor": "s6-operator", "reason": "Attempt resume"},
    )
    assert r_resume.status_code == 409

    r_sim = client.post(f"/api/rollouts/{rid}/simulate", json={"actor": "s6-operator"})
    assert r_sim.status_code == 409

    # Rollback MUST still succeed even with revoked approval
    r_rb = client.post(
        f"/api/rollouts/{rid}/rollback",
        json={"actor": "s6-operator", "reason": "Safe rollback after revoke"},
    )
    assert r_rb.status_code == 200
    assert r_rb.json()["status"] == "rolled_back"


# ---------------------------------------------------------------------------
# 2. Atomic Idempotent Job Submission under Concurrency
# ---------------------------------------------------------------------------


def test_concurrent_idempotent_job_submission_no_500_and_conflict_409(tmp_path: Path) -> None:
    client, store = _make_client(tmp_path)
    ctx = _bootstrap_passing_eval_and_approval(client)
    idem_key = "sprint6-concurrent-idem-key"
    payload = {
        "job_type": "policy_evaluation",
        "idempotency_key": idem_key,
        "payload": {
            "collection_id": ctx["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": ctx["policy_id"],
            "candidate_version": 1,
            "routing_strategy": "fixed_small",
        },
    }

    def _submit() -> tuple[int, str | None]:
        r = client.post("/api/jobs/evaluations", json=payload)
        return r.status_code, r.json().get("job_id") if r.status_code == 202 else None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: _submit(), range(6)))

    assert all(code == 202 for code, _ in results)
    job_ids = {jid for _, jid in results}
    assert len(job_ids) == 1
    assert len(store.list_evaluation_jobs()) == 1

    # Conflicting payload with same idempotency key -> 409
    conflict_payload = {
        "job_type": "policy_evaluation",
        "idempotency_key": idem_key,
        "payload": {
            "collection_id": ctx["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": ctx["policy_id"],
            "candidate_version": 1,
            "routing_strategy": "fixed_medium",
        },
    }
    r_conflict = client.post("/api/jobs/evaluations", json=conflict_payload)
    assert r_conflict.status_code == 409


# ---------------------------------------------------------------------------
# 3. Worker Shutdown & Retry Hardening
# ---------------------------------------------------------------------------


def test_worker_shutdown_marks_running_interrupted_and_retry_resets_started_at(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "worker_s6.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    app = create_app(cfg)
    store = RunStore(db_path)
    manager: EvaluationJobManager = app.state.job_manager

    # Create a queued job and manually claim it to simulate in-flight running job
    job = manager.submit_job(
        EvaluationJobSubmitRequest(
            job_type="workload_replay",
            payload={
                "collection_id": "col_nonexistent",
                "candidate_modes": ["fixed_small", "fixed_medium"],
            },
        ),
        auto_schedule=False,
    )
    claimed = store.claim_next_queued_job()
    assert claimed is not None and claimed["job_id"] == job.job_id
    assert claimed["started_at"] is not None

    # Graceful shutdown must mark running job as interrupted
    asyncio.run(manager.stop_worker())
    after_stop = store.get_evaluation_job(job.job_id)
    assert after_stop is not None
    assert after_stop["status"] == "interrupted"

    # Explicit retry resets started_at, progress_pct, completed_at, preserves attempt_count
    retried = manager.retry_job(job.job_id)
    assert retried.status == "queued"
    assert retried.started_at is None
    assert retried.progress_pct == 0
    assert retried.completed_at is None
    assert retried.attempt_count == 1


# ---------------------------------------------------------------------------
# 4. Offline Spend-Cap Planner (10 cases)
# ---------------------------------------------------------------------------


def test_spend_cap_planner_shadow_canary_blocked_insufficient_and_validation(
    tmp_path: Path,
) -> None:
    client, store = _make_client(tmp_path)
    ctx = _bootstrap_passing_eval_and_approval(client)

    ev = store.get_policy_evaluation(ctx["evaluation_id"])
    col = store.get_workload_collection(ctx["collection_id"])
    assert ev is not None and col is not None
    b_unit = float(ev["baseline_summary"]["mean_relative_cost_units"])
    c_unit = float(ev["candidate_summary"]["mean_relative_cost_units"])
    n_items = int(col["record_count"])

    # Case 1: Shadow exact formula + PASS
    expected_shadow = round(n_items * b_unit + n_items * c_unit, 6)
    r_shadow = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": ctx["evaluation_id"],
            "collection_id": ctx["collection_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": expected_shadow + 5.0,
        },
    )
    assert r_shadow.status_code == 201, r_shadow.text
    p_shadow = r_shadow.json()
    assert p_shadow["status"] == "PASS"
    assert p_shadow["projected_combined_cost_units"] == expected_shadow
    assert p_shadow["cost_unit_label"] == "simulated_relative_cost_units"
    assert p_shadow["execution_kind"] == "simulated_mock"

    # Case 2: Canary exact formula at 25% + PASS
    expected_canary = round(n_items * 0.75 * b_unit + n_items * 0.25 * c_unit, 6)
    r_canary = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": ctx["evaluation_id"],
            "collection_id": ctx["collection_id"],
            "rollout_mode": "canary",
            "rollout_pct": 25,
            "max_cost_cap_units": expected_canary + 1.0,
        },
    )
    assert r_canary.status_code == 201
    assert r_canary.json()["status"] == "PASS"
    assert r_canary.json()["projected_combined_cost_units"] == expected_canary

    # Case 3: Cap exceeded -> BLOCKED with negative headroom
    r_blocked = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": ctx["evaluation_id"],
            "collection_id": ctx["collection_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": 0.001,
        },
    )
    assert r_blocked.status_code == 201
    assert r_blocked.json()["status"] == "BLOCKED"
    assert r_blocked.json()["headroom_cost_units"] < 0

    # Case 4: Invalid non-positive cap -> 422
    r_bad_cap = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": ctx["evaluation_id"],
            "collection_id": ctx["collection_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": 0.0,
        },
    )
    assert r_bad_cap.status_code == 422

    # Case 5: Unknown evaluation -> 404
    r_404 = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": "eval_does_not_exist",
            "collection_id": ctx["collection_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": 100.0,
        },
    )
    assert r_404.status_code == 404

    # Case 6: Collection mismatch -> 409
    other_col_doc = dict(col)
    other_col_doc["collection_id"] = "other-col-s6"
    other_col_doc["content_sha256"] = "0" * 64
    store.save_workload_collection(other_col_doc)
    other_col = "other-col-s6"
    r_mismatch = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": ctx["evaluation_id"],
            "collection_id": other_col,
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": 100.0,
        },
    )
    assert r_mismatch.status_code == 409

    # Case 7: List & Get persisted plans
    r_list = client.get("/api/spend-cap-plans")
    assert r_list.status_code == 200
    assert len(r_list.json()["plans"]) == 3

    r_get = client.get(f"/api/spend-cap-plans/{p_shadow['plan_id']}")
    assert r_get.status_code == 200
    assert r_get.json()["plan_id"] == p_shadow["plan_id"]

    # Case 8: Missing cost evidence -> INSUFFICIENT_EVIDENCE (never 0)
    ev_missing = dict(ev)
    ev_missing["evaluation_id"] = "eval_missing_cost_s6"
    ev_missing["baseline_summary"] = dict(ev["baseline_summary"], mean_relative_cost_units=None)
    store.save_policy_evaluation(ev_missing)

    r_insuff = client.post(
        "/api/spend-cap-plans",
        json={
            "source_evaluation_id": "eval_missing_cost_s6",
            "collection_id": ctx["collection_id"],
            "rollout_mode": "shadow",
            "rollout_pct": 5,
            "max_cost_cap_units": 100.0,
        },
    )
    assert r_insuff.status_code == 201
    assert r_insuff.json()["status"] == "INSUFFICIENT_EVIDENCE"
    assert r_insuff.json()["projected_combined_cost_units"] is None

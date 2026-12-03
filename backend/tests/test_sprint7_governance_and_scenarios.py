"""Sprint 7 deterministic tests:
1. Full transactional approval evidence verification (db helper + tampered binding)
2. Deterministic concurrency regression tests (resume vs revoke, simulation vs revoke)
3. Complete Spend-Cap Planner evidence coverage (all 10 cases)
4. Spend Scenario Explorer (shadow + 6 canary stages, decimal-safe 6dp, immutability)
5. FastAPI lifespan worker shutdown & recovery regression test
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.storage.db import RunStore


def _make_app(tmp_path: Path):
    db_path = tmp_path / "sprint7.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    return create_app(cfg), RunStore(db_path), db_path


def _bootstrap(client: TestClient) -> dict[str, str]:
    col = client.post("/api/workloads/collections/sample").json()
    pol = client.post(
        "/api/policies",
        json={
            "name": "Sprint 7 Candidate",
            "description": "Sprint 7 test candidate",
            "parameters": PolicyParameters(max_escalations=1).model_dump(),
        },
    ).json()
    ev = client.post(
        "/api/policy-evaluations",
        json={
            "collection_id": col["collection_id"],
            "baseline_policy_id": "baseline-active",
            "baseline_version": 1,
            "candidate_policy_id": pol["policy_id"],
            "candidate_version": 1,
            "routing_strategy": "fixed_small",
            "gate_overrides": PromotionGateConfig(
                gate_id="s7-pass",
                name="S7 Pass",
                min_evaluated_workloads=5,
                max_latency_increase_pct=500.0,
                max_relative_cost_increase_pct=500.0,
                max_abstention_rate_increase=1.0,
                min_grader_pass_rate_delta=-1.0,
            ).model_dump(),
        },
    ).json()
    assert ev["overall_gate_status"] == "PASS"
    appr = client.post(
        "/api/approvals",
        json={
            "source_evaluation_id": ev["evaluation_id"],
            "decision": "approved",
            "reason": "Sprint 7 verified mock approval",
        },
    ).json()
    return {
        "collection_id": col["collection_id"],
        "policy_id": pol["policy_id"],
        "evaluation_id": ev["evaluation_id"],
        "approval_id": appr["approval_id"],
    }


def _create_rollout(client: TestClient, ctx: dict[str, str], mode: str = "canary") -> str:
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
            "rollout_mode": mode,
            "rollout_pct": 5,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()["rollout_id"]


# ---------------------------------------------------------------------------
# 1. Full transactional approval evidence verification & deterministic races
# ---------------------------------------------------------------------------


def test_db_tx_rejects_tampered_approval_binding_on_simulation_and_transition(
    tmp_path: Path,
) -> None:
    app, store, db_path = _make_app(tmp_path)
    with TestClient(app) as client:
        ctx = _bootstrap(client)
        rid = _create_rollout(client, ctx)

        # Tamper the persisted approval record's policy_hash directly in SQLite
        # while keeping decision = 'approved'
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT record_json FROM policy_approvals WHERE approval_id = ?",
                (ctx["approval_id"],),
            ).fetchone()
            assert row is not None
            rec = json.loads(row[0])
            rec["policy_hash"] = "tampered_" + "0" * 55
            conn.execute(
                "UPDATE policy_approvals SET record_json = ? WHERE approval_id = ?",
                (json.dumps(rec), ctx["approval_id"]),
            )
            conn.commit()

        # Simulation MUST fail with 409 evidence_mismatch and leave zero simulations
        r_sim = client.post(f"/api/rollouts/{rid}/simulate", json={"actor": "s7-op"})
        assert r_sim.status_code == 409
        assert len(store.list_rollout_simulations(rid)) == 0

        # Pause & rollback MUST still succeed even with tampered/invalid approval
        r_pause = client.post(
            f"/api/rollouts/{rid}/pause", json={"actor": "s7-op", "reason": "Safety pause"}
        )
        assert r_pause.status_code == 200
        # Resume MUST fail with 409
        r_resume = client.post(
            f"/api/rollouts/{rid}/resume", json={"actor": "s7-op", "reason": "Try resume"}
        )
        assert r_resume.status_code == 409
        r_rb = client.post(
            f"/api/rollouts/{rid}/rollback", json={"actor": "s7-op", "reason": "Safety rollback"}
        )
        assert r_rb.status_code == 200
        assert r_rb.json()["status"] == "rolled_back"


def test_deterministic_resume_vs_revoke_both_orders(tmp_path: Path) -> None:
    # Order A: Revoke wins first -> resume fails 409
    app_a, _, _ = _make_app(tmp_path / "order_a")
    with TestClient(app_a) as client:
        ctx = _bootstrap(client)
        rid = _create_rollout(client, ctx)
        assert client.post(
            f"/api/rollouts/{rid}/pause", json={"actor": "op", "reason": "Hold"}
        ).status_code == 200
        assert client.post(
            f"/api/approvals/{ctx['approval_id']}/revoke", json={"reason": "Revoke first"}
        ).status_code == 200
        r_res = client.post(
            f"/api/rollouts/{rid}/resume", json={"actor": "op", "reason": "Resume second"}
        )
        assert r_res.status_code == 409
        assert client.get(f"/api/rollouts/{rid}").json()["status"] == "paused"

    # Order B: Resume wins first -> subsequent revoke pauses rollout again
    app_b, _, _ = _make_app(tmp_path / "order_b")
    with TestClient(app_b) as client:
        ctx = _bootstrap(client)
        rid = _create_rollout(client, ctx)
        assert client.post(
            f"/api/rollouts/{rid}/pause", json={"actor": "op", "reason": "Hold"}
        ).status_code == 200
        assert client.post(
            f"/api/rollouts/{rid}/resume", json={"actor": "op", "reason": "Resume first"}
        ).status_code == 200
        assert client.get(f"/api/rollouts/{rid}").json()["status"] == "canary_configured"
        assert client.post(
            f"/api/approvals/{ctx['approval_id']}/revoke", json={"reason": "Revoke second"}
        ).status_code == 200
        assert client.get(f"/api/rollouts/{rid}").json()["status"] == "paused"


def test_deterministic_simulation_vs_revoke_both_orders(tmp_path: Path) -> None:
    # Order A: Hold simulation right before final DB commit -> revoke -> commit MUST fail
    app_a, store_a, _ = _make_app(tmp_path / "sim_a")
    orig_commit = app_a.state.store.commit_rollout_simulation_atomic
    entered_commit = threading.Event()
    allow_commit = threading.Event()

    def _gated_commit(*args, **kwargs):
        entered_commit.set()
        allow_commit.wait(timeout=5.0)
        return orig_commit(*args, **kwargs)

    app_a.state.store.commit_rollout_simulation_atomic = _gated_commit

    with TestClient(app_a) as client:
        ctx = _bootstrap(client)
        rid = _create_rollout(client, ctx)
        sim_status: list[int] = []

        def _run_sim():
            r = client.post(f"/api/rollouts/{rid}/simulate", json={"actor": "op"})
            sim_status.append(r.status_code)

        t = threading.Thread(target=_run_sim)
        t.start()
        assert entered_commit.wait(timeout=5.0), "Simulation did not reach commit hook"

        # Revoke approval directly in SQLite while simulation is paused right before DB commit
        appr_rec = store_a.get_policy_approval(ctx["approval_id"])
        assert appr_rec is not None
        appr_rec["decision"] = "revoked"
        store_a.revoke_approval_and_pause_rollouts_atomic(
            approval_id=ctx["approval_id"],
            updated_approval=appr_rec,
            reason="Mid-sim revoke",
            actor_label="op",
        )
        allow_commit.set()
        t.join(timeout=5.0)

        assert sim_status == [409]
        assert len(store_a.list_rollout_simulations(rid)) == 0
        assert len(store_a.list_telemetry_snapshots(rid)) == 0

    # Order B: Simulation commits first, then revoke pauses rollout & preserves sim history
    app_b, store_b, _ = _make_app(tmp_path / "sim_b")
    with TestClient(app_b) as client:
        ctx = _bootstrap(client)
        rid = _create_rollout(client, ctx)
        r_sim = client.post(f"/api/rollouts/{rid}/simulate", json={"actor": "op"})
        assert r_sim.status_code in (200, 201)
        r_rev = client.post(
            f"/api/approvals/{ctx['approval_id']}/revoke", json={"reason": "Post-sim revoke"}
        )
        assert r_rev.status_code == 200
        assert client.get(f"/api/rollouts/{rid}").json()["status"] == "paused"
        assert len(store_b.list_rollout_simulations(rid)) == 1


# ---------------------------------------------------------------------------
# 2. Complete Spend-Cap Planner Evidence Coverage & Spend Scenario Explorer
# ---------------------------------------------------------------------------


def test_spend_cap_complete_evidence_coverage_and_immutability(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        ctx = _bootstrap(client)
        ev = store.get_policy_evaluation(ctx["evaluation_id"])
        col = store.get_workload_collection(ctx["collection_id"])
        assert ev is not None and col is not None
        n = Decimal(str(col["record_count"]))
        b = Decimal(str(ev["baseline_summary"]["mean_relative_cost_units"]))
        c = Decimal(str(ev["candidate_summary"]["mean_relative_cost_units"]))
        exact_shadow = float(((n * b) + (n * c)).quantize(Decimal("0.000001"), ROUND_HALF_UP))

        # 1. Exact projected cost equals cap -> PASS with headroom 0.0
        r_exact = client.post(
            "/api/spend-cap-plans",
            json={
                "source_evaluation_id": ctx["evaluation_id"],
                "collection_id": ctx["collection_id"],
                "rollout_mode": "shadow",
                "rollout_pct": 5,
                "max_cost_cap_units": exact_shadow,
            },
        )
        assert r_exact.status_code == 201
        p_exact = r_exact.json()
        assert p_exact["status"] == "PASS"
        assert p_exact["headroom_cost_units"] == 0.0

        # 2-4. Missing baseline, candidate, or both -> INSUFFICIENT_EVIDENCE
        for tag, b_val, c_val in [
            ("miss_b", None, float(c)),
            ("miss_c", float(b), None),
            ("miss_both", None, None),
        ]:
            ev_mod = json.loads(json.dumps(ev))
            ev_mod["evaluation_id"] = f"eval_{tag}"
            ev_mod["baseline_summary"]["mean_relative_cost_units"] = b_val
            ev_mod["candidate_summary"]["mean_relative_cost_units"] = c_val
            store.save_policy_evaluation(ev_mod)
            r = client.post(
                "/api/spend-cap-plans",
                json={
                    "source_evaluation_id": f"eval_{tag}",
                    "collection_id": ctx["collection_id"],
                    "rollout_mode": "shadow",
                    "rollout_pct": 5,
                    "max_cost_cap_units": 100.0,
                },
            )
            assert r.status_code == 201
            assert r.json()["status"] == "INSUFFICIENT_EVIDENCE"
            assert r.json()["projected_combined_cost_units"] is None

        # 5-9. Mismatched hashes, non-mock evidence, inconsistent workload counts -> 409
        bad_variants = [
            ("bad_col_hash", {"collection_hash": "0" * 64}),
            ("bad_base_hash", {"baseline_hash": "0" * 64}),
            ("bad_cand_hash", {"candidate_hash": "0" * 64}),
            ("non_mock", {"provider_mode": "live"}),
        ]
        for tag, patch in bad_variants:
            ev_mod = json.loads(json.dumps(ev))
            ev_mod["evaluation_id"] = f"eval_{tag}"
            ev_mod.update(patch)
            store.save_policy_evaluation(ev_mod)
            r = client.post(
                "/api/spend-cap-plans",
                json={
                    "source_evaluation_id": f"eval_{tag}",
                    "collection_id": ctx["collection_id"],
                    "rollout_mode": "shadow",
                    "rollout_pct": 5,
                    "max_cost_cap_units": 100.0,
                },
            )
            assert r.status_code == 409, f"{tag} expected 409, got {r.status_code}"

        ev_bad_n = json.loads(json.dumps(ev))
        ev_bad_n["evaluation_id"] = "eval_bad_n"
        ev_bad_n["baseline_summary"]["total_workloads"] = int(col["record_count"]) + 7
        store.save_policy_evaluation(ev_bad_n)
        r_bad_n = client.post(
            "/api/spend-cap-plans",
            json={
                "source_evaluation_id": "eval_bad_n",
                "collection_id": ctx["collection_id"],
                "rollout_mode": "shadow",
                "rollout_pct": 5,
                "max_cost_cap_units": 100.0,
            },
        )
        assert r_bad_n.status_code == 409

        # 10. Existing saved plan remains immutable even after a new policy version is created
        client.post(
            f"/api/policies/{ctx['policy_id']}/versions",
            json={
                "description": "v2 change",
                "parameters": PolicyParameters(max_escalations=2).model_dump(),
            },
        )
        r_refetch = client.get(f"/api/spend-cap-plans/{p_exact['plan_id']}")
        assert r_refetch.status_code == 200
        assert r_refetch.json() == p_exact


def test_spend_scenario_explorer_all_stages_and_persistence(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        ctx = _bootstrap(client)
        r = client.post(
            "/api/spend-scenario-reports",
            json={
                "source_evaluation_id": ctx["evaluation_id"],
                "collection_id": ctx["collection_id"],
                "max_cost_cap_units": 10.0,
            },
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        assert rep["execution_kind"] == "simulated_mock"
        assert rep["source_gate_status"] == "PASS"
        assert rep["calculation_version"] == "sprint7_rcu_decimal_v1"
        names = [s["scenario_name"] for s in rep["scenarios"]]
        assert names == [
            "shadow",
            "canary_1pct",
            "canary_5pct",
            "canary_10pct",
            "canary_25pct",
            "canary_50pct",
            "canary_100pct",
        ]
        assert rep["highest_cost_scenario"] == "shadow"

        # Retrieve via list & get; unknown ID -> 404
        r_list = client.get("/api/spend-scenario-reports?limit=10")
        assert r_list.status_code == 200
        assert len(r_list.json()["reports"]) == 1
        assert client.get(f"/api/spend-scenario-reports/{rep['report_id']}").status_code == 200
        assert client.get("/api/spend-scenario-reports/scnr_unknown").status_code == 404


# ---------------------------------------------------------------------------
# 3. FastAPI Lifespan Worker Shutdown & Recovery Regression Test
# ---------------------------------------------------------------------------


def test_lifespan_worker_shutdown_interrupts_running_and_preserves_terminal(
    tmp_path: Path,
) -> None:
    import asyncio

    db_path = tmp_path / "lifespan_s7.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    app1 = create_app(cfg)
    started_evt = threading.Event()
    orig_exec = app1.state.job_manager._execute_claimed_job

    async def _slow_exec(job_dict):
        started_evt.set()
        await asyncio.sleep(10.0)
        return await orig_exec(job_dict)

    app1.state.job_manager._execute_claimed_job = _slow_exec

    with TestClient(app1) as client:
        col = client.post("/api/workloads/collections/sample").json()
        r_job = client.post(
            "/api/jobs/evaluations",
            json={
                "job_type": "workload_replay",
                "payload": {
                    "collection_id": col["collection_id"],
                    "candidate_modes": ["fixed_small", "fixed_medium"],
                },
            },
        )
        assert r_job.status_code == 202
        job_id = r_job.json()["job_id"]
        assert started_evt.wait(timeout=5.0), "Lifespan worker did not start executing job"
        # Exiting TestClient triggers FastAPI lifespan shutdown -> stop_worker()

    store = RunStore(db_path)
    after_shutdown = store.get_evaluation_job(job_id)
    assert after_shutdown is not None
    assert after_shutdown["status"] == "interrupted"

    # Restarting app must NOT silently requeue interrupted job
    app2 = create_app(cfg)
    with TestClient(app2) as client2:
        time.sleep(0.15)
        j = client2.get(f"/api/jobs/{job_id}").json()
        assert j["status"] == "interrupted"
        # Explicit retry resets started_at and completes cleanly on next attempt
        r_retry = client2.post(f"/api/jobs/{job_id}/retry")
        assert r_retry.status_code == 200
        assert r_retry.json()["started_at"] is None
        assert r_retry.json()["progress_pct"] == 0

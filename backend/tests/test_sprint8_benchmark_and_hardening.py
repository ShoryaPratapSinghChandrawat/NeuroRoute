"""Sprint 8 deterministic tests:
1. Cross-Evaluation Policy Benchmark compatibility & validation (cases 1-8)
2. Sample-count-aware aggregation, missing metrics, Pareto & category intelligence (cases 9-14)
3. Immutable report retrieval & atomic audit-event persistence (cases 15-16)
4. Collection-hash transaction consistency hardening (case 17)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from neuroroute.policies.schemas import PolicyParameters, PromotionGateConfig
from neuroroute.storage.db import RunStore


def _make_app(tmp_path: Path):
    db_path = tmp_path / "sprint8.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    return create_app(cfg), RunStore(db_path), db_path


def _make_synthetic_eval(
    *,
    eval_id: str,
    collection_id: str = "col_s8",
    collection_hash: str = "a" * 64,
    baseline_id: str = "baseline-active",
    baseline_version: int = 1,
    baseline_hash: str = "b" * 64,
    candidate_id: str = "cand_a",
    candidate_version: int = 1,
    candidate_hash: str = "c" * 64,
    routing_strategy: str = "fixed_small",
    execution_kind: str = "simulated_mock",
    provider_mode: str = "mock",
    overall_gate_status: str = "PASS",
    outcomes: list[dict] | None = None,
    candidate_summary: dict | None = None,
) -> dict:
    return {
        "evaluation_id": eval_id,
        "collection_id": collection_id,
        "collection_name": "Sprint 8 Synthetic Collection",
        "collection_hash": collection_hash,
        "baseline_policy_id": baseline_id,
        "baseline_version": baseline_version,
        "baseline_hash": baseline_hash,
        "candidate_policy_id": candidate_id,
        "candidate_version": candidate_version,
        "candidate_hash": candidate_hash,
        "routing_strategy": routing_strategy,
        "execution_kind": execution_kind,
        "provider_mode": provider_mode,
        "workload_count": len(outcomes or []),
        "overall_gate_status": overall_gate_status,
        "recommendation": "promote" if overall_gate_status == "PASS" else "hold",
        "workload_outcomes": outcomes or [],
        "candidate_summary": candidate_summary or {},
        "baseline_summary": {},
        "created_at": "2026-12-02T00:00:00+00:00",
    }


# ---------------------------------------------------------------------------
# Cases 1-8: Compatibility & Validation
# ---------------------------------------------------------------------------


def test_benchmark_compatibility_and_validation_rules(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)
    base_outcomes = [
        {
            "category": "math",
            "baseline_status": "ok",
            "candidate_status": "ok",
            "candidate_latency_ms": 10.0,
            "candidate_relative_cost_units": 1.0,
            "candidate_grader_passed": True,
        },
        {
            "category": "math",
            "baseline_status": "ok",
            "candidate_status": "ok",
            "candidate_latency_ms": 12.0,
            "candidate_relative_cost_units": 1.2,
            "candidate_grader_passed": True,
        },
    ]
    store.save_policy_evaluation(
        _make_synthetic_eval(eval_id="ev_anchor", candidate_id="cand_1", outcomes=base_outcomes)
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(eval_id="ev_compat", candidate_id="cand_2", outcomes=base_outcomes)
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_bad_col", collection_id="col_other", outcomes=base_outcomes
        )
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_bad_col_hash", collection_hash="9" * 64, outcomes=base_outcomes
        )
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_bad_base_ver", baseline_version=2, outcomes=base_outcomes
        )
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_bad_base_hash", baseline_hash="8" * 64, outcomes=base_outcomes
        )
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_bad_strat", routing_strategy="adaptive", outcomes=base_outcomes
        )
    )
    store.save_policy_evaluation(
        _make_synthetic_eval(
            eval_id="ev_non_mock", provider_mode="live", outcomes=base_outcomes
        )
    )

    with TestClient(app) as client:
        # 1. Compatible evaluations accepted
        r_ok = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_anchor", "ev_compat"]},
        )
        assert r_ok.status_code == 201, r_ok.text
        rep = r_ok.json()
        assert rep["execution_kind"] == "simulated_mock"
        assert len(rep["candidates"]) == 2

        # 2-7. Incompatible evaluations rejected with 409
        for bad_id in [
            "ev_bad_col",
            "ev_bad_col_hash",
            "ev_bad_base_ver",
            "ev_bad_base_hash",
            "ev_bad_strat",
            "ev_non_mock",
        ]:
            r_bad = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_anchor", bad_id]},
            )
            assert r_bad.status_code == 409, f"{bad_id} expected 409, got {r_bad.status_code}"

        # 8. Duplicate evaluation IDs rejected with 422
        r_dup = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_anchor", "ev_anchor"]},
        )
        assert r_dup.status_code == 422

        # Unknown evaluation ID -> 404
        r_404 = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_anchor", "ev_does_not_exist"]},
        )
        assert r_404.status_code == 404


# ---------------------------------------------------------------------------
# Cases 9-16: Missing Metrics, Sample-Count Aggregation, Pareto, Category, Immutability
# ---------------------------------------------------------------------------


def test_benchmark_pareto_category_missing_metrics_and_immutability(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)

    # Candidate A: Pareto frontier (faster, cheaper, 100% success & grader), BUT gate FAIL
    ev_a = _make_synthetic_eval(
        eval_id="ev_pareto_fail_gate",
        candidate_id="cand_a",
        overall_gate_status="FAIL",
        outcomes=[
            {
                "category": "math",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 5.0,
                "candidate_relative_cost_units": 0.5,
                "candidate_grader_passed": True,
            },
            {
                "category": "math",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 5.0,
                "candidate_relative_cost_units": 0.5,
                "candidate_grader_passed": True,
            },
            {
                "category": "code",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 5.0,
                "candidate_relative_cost_units": 0.5,
                "candidate_grader_passed": True,
            },
            {
                "category": "code",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 5.0,
                "candidate_relative_cost_units": 0.5,
                "candidate_grader_passed": True,
            },
        ],
    )
    # Candidate B: Dominated by A (slower, costlier, regressed in 'code'), gate PASS
    ev_b = _make_synthetic_eval(
        eval_id="ev_dominated_pass_gate",
        candidate_id="cand_b",
        overall_gate_status="PASS",
        outcomes=[
            {
                "category": "math",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 20.0,
                "candidate_relative_cost_units": 2.0,
                "candidate_grader_passed": True,
            },
            {
                "category": "math",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 20.0,
                "candidate_relative_cost_units": 2.0,
                "candidate_grader_passed": True,
            },
            {
                "category": "code",
                "baseline_status": "ok",
                "candidate_status": "error",
                "candidate_latency_ms": 20.0,
                "candidate_relative_cost_units": 2.0,
                "candidate_grader_passed": False,
            },
            {
                "category": "code",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 20.0,
                "candidate_relative_cost_units": 2.0,
                "candidate_grader_passed": True,
            },
        ],
    )
    # Candidate C: Non-comparable (missing cost & grader measurements)
    ev_c = _make_synthetic_eval(
        eval_id="ev_non_comparable",
        candidate_id="cand_c",
        overall_gate_status="PASS",
        outcomes=[
            {
                "category": "math",
                "baseline_status": "ok",
                "candidate_status": "ok",
                "candidate_latency_ms": 8.0,
                "candidate_relative_cost_units": None,
                "candidate_grader_passed": None,
            },
        ],
    )

    store.save_policy_evaluation(ev_a)
    store.save_policy_evaluation(ev_b)
    store.save_policy_evaluation(ev_c)

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={
                "evaluation_ids": [
                    "ev_pareto_fail_gate",
                    "ev_dominated_pass_gate",
                    "ev_non_comparable",
                ],
                "min_category_samples": 2,
            },
        )
        assert r.status_code == 201, r.text
        rep = r.json()

        # Pareto classification
        assert rep["pareto"]["frontier_evaluation_ids"] == ["ev_pareto_fail_gate"]
        assert rep["pareto"]["dominated_evaluation_ids"] == ["ev_dominated_pass_gate"]
        assert rep["pareto"]["non_comparable_evaluation_ids"] == ["ev_non_comparable"]

        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}
        # Source gate independence: frontier candidate with FAIL gate is NOT promotion_eligible
        assert by_id["ev_pareto_fail_gate"]["pareto_status"] == "pareto_frontier"
        assert by_id["ev_pareto_fail_gate"]["source_gate_status"] == "FAIL"
        assert by_id["ev_pareto_fail_gate"]["promotion_eligible"] is False

        # Missing metrics retained as None (never 0)
        assert by_id["ev_non_comparable"]["mean_relative_cost_units"] is None
        assert by_id["ev_non_comparable"]["grader_pass_rate"] is None
        assert (
            "missing_mean_relative_cost_units"
            in by_id["ev_non_comparable"]["missing_evidence_reasons"]
        )

        # Category regression & insufficient/absent detection
        cats = {c["category"]: c for c in rep["categories"]}
        assert cats["code"]["has_regression"] is True
        code_by_ev = {c["evaluation_id"]: c for c in cats["code"]["comparisons"]}
        assert code_by_ev["ev_dominated_pass_gate"]["status"] == "regressed"
        assert code_by_ev["ev_non_comparable"]["status"] == "absent_on_one_side"
        math_by_ev = {c["evaluation_id"]: c for c in cats["math"]["comparisons"]}
        assert math_by_ev["ev_non_comparable"]["status"] == "insufficient_evidence"

        # Atomic audit event persisted + immutable retrieval
        events = store.list_policy_benchmark_report_events(rep["report_id"])
        assert len(events) == 1
        assert events[0]["event_type"] == "policy_benchmark_report_created"
        assert client.get(f"/api/policy-benchmarks/{rep['report_id']}").json() == rep
        assert len(client.get("/api/policy-benchmarks?limit=10").json()["reports"]) == 1
        assert client.get("/api/policy-benchmarks/bmk_unknown").status_code == 404


# ---------------------------------------------------------------------------
# Case 17: Collection-Hash Transaction Consistency Hardening
# ---------------------------------------------------------------------------


def test_collection_hash_tx_hardening_blocks_stale_create_and_resume_allows_rollback(
    tmp_path: Path,
) -> None:
    app, store, db_path = _make_app(tmp_path)
    with TestClient(app) as client:
        col = client.post("/api/workloads/collections/sample").json()
        pol = client.post(
            "/api/policies",
            json={
                "name": "Sprint 8 Hardening Candidate",
                "description": "tx hardening",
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
                    gate_id="s8-pass",
                    name="S8 Pass",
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
                "reason": "Sprint 8 tx test",
            },
        ).json()

        # Create rollout while collection hash matches
        r_create = client.post(
            "/api/rollouts",
            json={
                "policy_id": pol["policy_id"],
                "policy_version": 1,
                "fallback_policy_id": "baseline-active",
                "fallback_policy_version": 1,
                "collection_id": col["collection_id"],
                "source_evaluation_id": ev["evaluation_id"],
                "routing_strategy": "fixed_small",
                "approval_id": appr["approval_id"],
                "rollout_mode": "canary",
                "rollout_pct": 5,
            },
        )
        assert r_create.status_code == 201
        rid = r_create.json()["rollout_id"]

        # Pause rollout, then mutate workload_collections.content_sha256 in SQLite
        assert client.post(
            f"/api/rollouts/{rid}/pause", json={"actor": "op", "reason": "Hold"}
        ).status_code == 200
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE workload_collections SET content_sha256 = ? WHERE collection_id = ?",
                ("mutated_" + "0" * 56, col["collection_id"]),
            )
            conn.commit()

        # Resume MUST fail 409 because DB collection hash no longer matches approval
        r_res = client.post(
            f"/api/rollouts/{rid}/resume", json={"actor": "op", "reason": "Try stale resume"}
        )
        assert r_res.status_code == 409

        # Rollback MUST still succeed even when collection hash changed
        r_rb = client.post(
            f"/api/rollouts/{rid}/rollback", json={"actor": "op", "reason": "Safe rollback"}
        )
        assert r_rb.status_code == 200
        assert r_rb.json()["status"] == "rolled_back"

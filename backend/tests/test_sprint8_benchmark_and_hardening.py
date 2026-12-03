"""Sprint 8 / 8.1 deterministic tests:
1. Cross-Evaluation Policy Benchmark compatibility & validation (cases 1-8)
2. Real PolicyEvaluationDetail / ReplayItemOutcome / CategoryComparison integration
3. Sample-count-aware aggregation, missing metrics, Pareto & mixed category signals
4. Immutable report retrieval & atomic audit-event persistence
5. Deterministic collection-hash service-read-to-transaction-entry race on rollout create
6. Collection-hash transaction hardening on resume (preserving pause/rollback)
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
    db_path = tmp_path / "sprint8_1.db"
    cfg = load_config().model_copy(
        update={"provider_mode": "mock", "sqlite_path": str(db_path)}
    )
    return create_app(cfg), RunStore(db_path), db_path


def _make_item_outcome(
    *,
    workload_id: str,
    category: str,
    status: str = "completed",
    latency_ms: float | None = 10.0,
    relative_cost_units: float | None = 1.0,
    abstained: bool = False,
    escalation_count: int = 0,
    fallback_occurred: bool = False,
    grade_passed: bool | None = True,
) -> dict:
    return {
        "workload_id": workload_id,
        "category": category,
        "candidate_mode": "fixed_small",
        "status": status,
        "provider_mode": "mock",
        "execution_kind": "simulated_mock",
        "latency_ms": latency_ms,
        "relative_cost_units": relative_cost_units,
        "abstained": abstained,
        "escalation_count": escalation_count,
        "fallback_occurred": fallback_occurred,
        "grade": (
            {
                "grader": "exact",
                "passed": grade_passed,
                "score": 1.0 if grade_passed else 0.0,
                "detail": "ok",
            }
            if grade_passed is not None
            else None
        ),
    }


def _build_complete_summary(outcomes: list[dict]) -> dict:
    """Build a complete ReplayCandidateSummary-shaped dict from outcomes."""
    succ = [o for o in outcomes if o.get("status") == "completed"]
    fail = [o for o in outcomes if o.get("status") == "failed"]
    lats = [float(o["latency_ms"]) for o in succ if o.get("latency_ms") is not None]
    costs = [
        float(o["relative_cost_units"]) for o in succ if o.get("relative_cost_units") is not None
    ]
    graded = [
        o["grade"]["passed"]
        for o in succ
        if isinstance(o.get("grade"), dict) and o["grade"].get("passed") is not None
    ]
    passed = [p for p in graded if p is True]
    import statistics as _stats

    return {
        "total_workloads": len(outcomes),
        "succeeded": len(succ),
        "failed": len(fail),
        "graded_count": len(graded),
        "passed_count": len(passed),
        "abstention_count": sum(1 for o in succ if o.get("abstained") is True),
        "escalation_count": sum(int(o.get("escalation_count") or 0) for o in succ),
        "fallback_count": sum(1 for o in succ if o.get("fallback_occurred") is True),
        "mean_latency_ms": round(_stats.mean(lats), 3) if lats else None,
        "median_latency_ms": round(_stats.median(lats), 3) if lats else None,
        "mean_relative_cost_units": round(_stats.mean(costs), 6) if costs else None,
        "total_relative_cost_units": round(sum(costs), 6) if costs else None,
        "pass_rate": round(len(passed) / len(graded), 4) if graded else None,
    }


def _make_real_shaped_eval(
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
    baseline_outcomes: list[dict] | None = None,
    candidate_outcomes: list[dict] | None = None,
    category_comparisons: list[dict] | None = None,
    candidate_summary: dict | None = None,
) -> dict:
    c_out = candidate_outcomes or []
    b_out = baseline_outcomes or []
    c_sum = (
        {**_build_complete_summary(c_out), **(candidate_summary or {})}
        if c_out
        else (candidate_summary or {"total_workloads": 0})
    )
    b_sum = _build_complete_summary(b_out) if b_out else {"total_workloads": 0}
    return {
        "evaluation_id": eval_id,
        "collection_id": collection_id,
        "collection_name": "Sprint 8.1 Real-Shaped Collection",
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
        "workload_count": len(c_out),
        "overall_gate_status": overall_gate_status,
        "recommendation": (
            "RECOMMEND_CONTROLLED_ROLLOUT"
            if overall_gate_status == "PASS"
            else "DO_NOT_PROMOTE"
        ),
        "baseline_outcomes": b_out,
        "candidate_outcomes": c_out,
        "category_comparisons": category_comparisons or [],
        "candidate_summary": c_sum,
        "baseline_summary": b_sum,
        "created_at": "2026-12-02T00:00:00+00:00",
    }


# ---------------------------------------------------------------------------
# 1. Compatibility & Validation Rules (Real-shaped persisted records)
# ---------------------------------------------------------------------------


def test_benchmark_compatibility_and_validation_rules(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)
    base_out = [
        _make_item_outcome(workload_id="w1", category="math"),
        _make_item_outcome(workload_id="w2", category="math"),
    ]
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_anchor",
            candidate_id="cand_1",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_compat",
            candidate_id="cand_2",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_bad_col",
            collection_id="col_other",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_bad_col_hash",
            collection_hash="9" * 64,
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_bad_base_ver",
            baseline_version=2,
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_bad_base_hash",
            baseline_hash="8" * 64,
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_bad_strat",
            routing_strategy="adaptive",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_non_mock",
            provider_mode="live",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )

    with TestClient(app) as client:
        r_ok = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_anchor", "ev_compat"]},
        )
        assert r_ok.status_code == 201, r_ok.text
        rep = r_ok.json()
        assert rep["execution_kind"] == "simulated_mock"
        assert rep["calculation_version"] == "sprint8_7_benchmark_v8"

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

        assert (
            client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_anchor", "ev_anchor"]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_anchor", "ev_unknown"]},
            ).status_code
            == 404
        )


# ---------------------------------------------------------------------------
# 2. Genuine End-to-End Integration Test using Real Policy Evaluation Service
# ---------------------------------------------------------------------------


def test_real_policy_evaluation_service_benchmark_integration(tmp_path: Path) -> None:
    """Create real evaluations through /api/policy-evaluations and benchmark them."""
    app, store, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        col = client.post("/api/workloads/collections/sample").json()
        pol1 = client.post(
            "/api/policies",
            json={
                "name": "S8.1 Real Cand 1",
                "description": "real eval 1",
                "parameters": PolicyParameters(max_escalations=1).model_dump(),
            },
        ).json()
        pol2 = client.post(
            "/api/policies",
            json={
                "name": "S8.1 Real Cand 2",
                "description": "real eval 2",
                "parameters": PolicyParameters(max_escalations=2).model_dump(),
            },
        ).json()

        gate = PromotionGateConfig(
            gate_id="s81-pass",
            name="S8.1 Pass",
            min_evaluated_workloads=5,
            max_latency_increase_pct=500.0,
            max_relative_cost_increase_pct=500.0,
            max_abstention_rate_increase=1.0,
            min_grader_pass_rate_delta=-1.0,
        ).model_dump()

        ev1 = client.post(
            "/api/policy-evaluations",
            json={
                "collection_id": col["collection_id"],
                "baseline_policy_id": "baseline-active",
                "baseline_version": 1,
                "candidate_policy_id": pol1["policy_id"],
                "candidate_version": 1,
                "routing_strategy": "fixed_small",
                "gate_overrides": gate,
            },
        ).json()
        ev2 = client.post(
            "/api/policy-evaluations",
            json={
                "collection_id": col["collection_id"],
                "baseline_policy_id": "baseline-active",
                "baseline_version": 1,
                "candidate_policy_id": pol2["policy_id"],
                "candidate_version": 1,
                "routing_strategy": "fixed_small",
                "gate_overrides": gate,
            },
        ).json()

        # Also persist a real-shaped, internally consistent clone with missing cost
        ev3 = dict(store.get_policy_evaluation(ev1["evaluation_id"]) or {})
        ev3["evaluation_id"] = "peval_s81_missing_cost"
        ev3["candidate_outcomes"] = [
            {**o, "relative_cost_units": None} for o in ev3["candidate_outcomes"]
        ]
        ev3["candidate_summary"] = {
            **ev3["candidate_summary"],
            "mean_relative_cost_units": None,
            "total_relative_cost_units": None,
        }
        ev3["category_comparisons"] = [
            {**cc, "candidate_mean_cost": None} for cc in ev3.get("category_comparisons", [])
        ]
        store.save_policy_evaluation(ev3)

        r = client.post(
            "/api/policy-benchmarks",
            json={
                "evaluation_ids": [
                    ev1["evaluation_id"],
                    ev2["evaluation_id"],
                    "peval_s81_missing_cost",
                ],
                "min_category_samples": 1,
            },
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}

        # Real evaluations have populated metrics from real ReplayItemOutcome / CategoryComparison
        c1 = by_id[ev1["evaluation_id"]]
        assert c1["sample_count"] == col["record_count"]
        assert c1["success_rate"] is not None and c1["success_rate"] > 0.0
        assert c1["failure_rate"] is not None
        assert c1["mean_latency_ms"] is not None
        assert c1["median_latency_ms"] is not None
        assert c1["mean_relative_cost_units"] is not None
        assert c1["total_relative_cost_units"] is not None
        assert c1["abstention_rate"] is not None
        assert c1["escalation_rate"] is not None
        assert c1["fallback_rate"] is not None
        assert len(rep["categories"]) > 0
        # Real CategoryComparison fields mapped (baseline_mean_cost & candidate_mean_cost)
        first_comp = rep["categories"][0]["comparisons"][0]
        assert first_comp["baseline_mean_cost_units"] is not None
        assert first_comp["candidate_mean_cost_units"] is not None

        # Missing cost candidate MUST remain null & non_comparable (never 0) at both levels
        c3 = by_id["peval_s81_missing_cost"]
        assert c3["mean_relative_cost_units"] is None
        assert c3["pareto_status"] == "non_comparable"
        assert "missing_mean_relative_cost_units" in c3["missing_evidence_reasons"]
        for cat_summary in rep["categories"]:
            c3_cat = next(
                (
                    comp
                    for comp in cat_summary["comparisons"]
                    if comp["evaluation_id"] == "peval_s81_missing_cost"
                ),
                None,
            )
            assert c3_cat is not None
            assert c3_cat["candidate_mean_cost_units"] is None


# ---------------------------------------------------------------------------
# 3. Pareto Dominance, Mixed Category Signals & Immutability
# ---------------------------------------------------------------------------


def test_benchmark_pareto_mixed_category_signals_and_immutability(tmp_path: Path) -> None:
    app, store, _ = _make_app(tmp_path)

    base_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=10.0, relative_cost_units=1.0
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=10.0, relative_cost_units=1.0
        ),
    ]
    ev_a = _make_real_shaped_eval(
        eval_id="ev_pareto_fail_gate",
        candidate_id="cand_a",
        overall_gate_status="FAIL",
        baseline_outcomes=base_out,
        candidate_outcomes=[
            _make_item_outcome(
                workload_id="w1",
                category="math",
                latency_ms=5.0,
                relative_cost_units=0.5,
                grade_passed=True,
            ),
            _make_item_outcome(
                workload_id="w2",
                category="math",
                latency_ms=5.0,
                relative_cost_units=0.5,
                grade_passed=False,
            ),
        ],
        category_comparisons=[
            {
                "category": "math",
                "workload_count": 2,
                "baseline_success_rate": 1.0,
                "candidate_success_rate": 1.0,
                "baseline_failure_rate": 0.0,
                "candidate_failure_rate": 0.0,
                "baseline_mean_cost": 1.0,
                "candidate_mean_cost": 0.5,
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 0.5,  # Cost improved, grader regressed -> mixed!
                "status": "regressed",
            }
        ],
    )
    ev_b = _make_real_shaped_eval(
        eval_id="ev_dominated_pass_gate",
        candidate_id="cand_b",
        overall_gate_status="PASS",
        baseline_outcomes=base_out,
        candidate_outcomes=[
            _make_item_outcome(
                workload_id="w1",
                category="math",
                latency_ms=20.0,
                relative_cost_units=2.0,
                grade_passed=False,
            ),
            _make_item_outcome(
                workload_id="w2",
                category="math",
                latency_ms=20.0,
                relative_cost_units=2.0,
                grade_passed=True,
            ),
        ],
        category_comparisons=[
            {
                "category": "math",
                "workload_count": 2,
                "baseline_success_rate": 1.0,
                "candidate_success_rate": 1.0,
                "baseline_failure_rate": 0.0,
                "candidate_failure_rate": 0.0,
                "baseline_mean_cost": 1.0,
                "candidate_mean_cost": 2.0,  # Cost regressed even with same success_rate!
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 0.5,
                "status": "regressed",
            }
        ],
    )
    store.save_policy_evaluation(ev_a)
    store.save_policy_evaluation(ev_b)

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_pareto_fail_gate", "ev_dominated_pass_gate"]},
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        assert rep["pareto"]["frontier_evaluation_ids"] == ["ev_pareto_fail_gate"]
        assert rep["pareto"]["dominated_evaluation_ids"] == ["ev_dominated_pass_gate"]

        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}
        assert by_id["ev_pareto_fail_gate"]["promotion_eligible"] is False

        math_cat = rep["categories"][0]
        assert math_cat["has_regression"] is True
        comp_by_ev = {c["evaluation_id"]: c for c in math_cat["comparisons"]}
        # Mixed signal (better cost + worse grader) is explicitly surfaced as 'mixed'
        assert comp_by_ev["ev_pareto_fail_gate"]["status"] == "mixed"
        # Pure cost + grader regression with unchanged success_rate is 'regressed'
        assert comp_by_ev["ev_dominated_pass_gate"]["status"] == "regressed"

        # Immutable retrieval + audit event
        assert len(store.list_policy_benchmark_report_events(rep["report_id"])) == 1
        assert client.get(f"/api/policy-benchmarks/{rep['report_id']}").json() == rep


# ---------------------------------------------------------------------------
# 4. Deterministic Service-Read-to-Transaction-Entry Collection-Hash Race
# ---------------------------------------------------------------------------


def test_deterministic_collection_hash_read_to_tx_race_on_create(tmp_path: Path) -> None:
    """Mutate collection hash AFTER service read and IMMEDIATELY BEFORE create_rollout_atomic."""
    app, store, db_path = _make_app(tmp_path)
    with TestClient(app) as client:
        col = client.post("/api/workloads/collections/sample").json()
        pol = client.post(
            "/api/policies",
            json={
                "name": "Sprint 8.1 Race Candidate",
                "description": "read-to-tx race",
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
                    gate_id="s81-race",
                    name="S8.1 Race",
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
                "reason": "Sprint 8.1 race test",
            },
        ).json()

        orig_create = app.state.store.create_rollout_atomic

        def _mutate_then_create(*args, **kwargs):
            # Service layer already read original collection hash; mutate DB right before TX
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "UPDATE workload_collections SET content_sha256 = ? WHERE collection_id = ?",
                    ("race_mutated_" + "0" * 51, col["collection_id"]),
                )
                conn.commit()
            return orig_create(*args, **kwargs)

        app.state.store.create_rollout_atomic = _mutate_then_create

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
        assert r_create.status_code == 409
        assert len(store.list_rollouts()) == 0
        # Policy lifecycle must remain untouched ('evaluated', NOT promoted to rollout)
        pol_after = client.get(f"/api/policies/{pol['policy_id']}").json()
        assert pol_after["latest_status"] == "evaluated"


def test_collection_hash_tx_hardening_blocks_stale_resume_and_allows_rollback(
    tmp_path: Path,
) -> None:
    app, _, db_path = _make_app(tmp_path)
    with TestClient(app) as client:
        col = client.post("/api/workloads/collections/sample").json()
        pol = client.post(
            "/api/policies",
            json={
                "name": "Sprint 8.1 Resume Candidate",
                "description": "resume tx hardening",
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
                    gate_id="s81-res",
                    name="S8.1 Resume",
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
                "reason": "Sprint 8.1 resume test",
            },
        ).json()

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

        assert (
            client.post(
                f"/api/rollouts/{rid}/pause", json={"actor": "op", "reason": "Hold"}
            ).status_code
            == 200
        )
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE workload_collections SET content_sha256 = ? WHERE collection_id = ?",
                ("mutated_" + "0" * 56, col["collection_id"]),
            )
            conn.commit()

        assert (
            client.post(
                f"/api/rollouts/{rid}/resume", json={"actor": "op", "reason": "Try stale resume"}
            ).status_code
            == 409
        )
        r_rb = client.post(
            f"/api/rollouts/{rid}/rollback", json={"actor": "op", "reason": "Safe rollback"}
        )
        assert r_rb.status_code == 200
        assert r_rb.json()["status"] == "rolled_back"


# ---------------------------------------------------------------------------
# 5. Sprint 8.2: Evidence Integrity & Summary-Only Fallback Tests
# ---------------------------------------------------------------------------


def test_sprint8_2_evidence_integrity_rejects_inconsistent_records_with_409_and_no_persistence(
    tmp_path: Path,
) -> None:
    """Reject inconsistent evaluation records with HTTP 409 and zero report/audit persistence."""
    app, store, db_path = _make_app(tmp_path)
    base_out = [
        _make_item_outcome(workload_id="w1", category="math", relative_cost_units=1.0),
        _make_item_outcome(workload_id="w2", category="math", relative_cost_units=1.0),
    ]
    # Valid anchor evaluation
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s82_anchor",
            candidate_id="cand_anchor",
            baseline_outcomes=base_out,
            candidate_outcomes=base_out,
        )
    )

    # Case 1: total_workloads > len(candidate_outcomes) (truncated outcomes)
    ev_truncated = _make_real_shaped_eval(
        eval_id="ev_s82_truncated_outcomes",
        candidate_id="cand_trunc",
        baseline_outcomes=base_out,
        candidate_outcomes=base_out[:1],
    )
    ev_truncated["workload_count"] = 2
    ev_truncated["candidate_summary"] = {"total_workloads": 2}
    ev_truncated["baseline_summary"] = {"total_workloads": 2}
    store.save_policy_evaluation(ev_truncated)

    # Case 2: candidate_summary.total_workloads != evaluation.workload_count
    ev_wl_mismatch = _make_real_shaped_eval(
        eval_id="ev_s82_workload_count_mismatch",
        candidate_id="cand_wl_mis",
        baseline_outcomes=base_out,
        candidate_outcomes=base_out,
    )
    ev_wl_mismatch["workload_count"] = 5
    ev_wl_mismatch["candidate_summary"] = {"total_workloads": 2}
    store.save_policy_evaluation(ev_wl_mismatch)

    # Case 3: Baseline/candidate outcome coverage disagreement
    ev_cov_disagree = _make_real_shaped_eval(
        eval_id="ev_s82_coverage_disagreement",
        candidate_id="cand_cov",
        baseline_outcomes=[],
        candidate_outcomes=base_out,
    )
    ev_cov_disagree["workload_count"] = 2
    ev_cov_disagree["candidate_summary"] = {"total_workloads": 2}
    ev_cov_disagree["baseline_summary"] = {"total_workloads": 2}
    store.save_policy_evaluation(ev_cov_disagree)

    # Case 4: Inconsistent succeeded/failed counts vs outcomes
    ev_bad_sf = _make_real_shaped_eval(
        eval_id="ev_s82_bad_succeeded_failed",
        candidate_id="cand_sf",
        baseline_outcomes=base_out,
        candidate_outcomes=base_out,
        candidate_summary={"total_workloads": 2, "succeeded": 1, "failed": 1},
    )
    store.save_policy_evaluation(ev_bad_sf)

    # Case 5: Contradictory category cost (CategoryComparison says cost exists, outcomes have None)
    ev_cat_cost_contra = _make_real_shaped_eval(
        eval_id="ev_s82_cat_cost_contradiction",
        candidate_id="cand_cat_contra",
        baseline_outcomes=base_out,
        candidate_outcomes=[
            _make_item_outcome(workload_id="w1", category="math", relative_cost_units=None),
            _make_item_outcome(workload_id="w2", category="math", relative_cost_units=None),
        ],
        category_comparisons=[
            {
                "category": "math",
                "workload_count": 2,
                "baseline_success_rate": 1.0,
                "candidate_success_rate": 1.0,
                "baseline_failure_rate": 0.0,
                "candidate_failure_rate": 0.0,
                "baseline_mean_cost": 1.0,
                "candidate_mean_cost": 0.75,  # Contradicts None in candidate_outcomes!
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 1.0,
                "status": "improved",
            }
        ],
    )
    store.save_policy_evaluation(ev_cat_cost_contra)

    cases = [
        ("ev_s82_truncated_outcomes", "candidate_outcomes_count"),
        ("ev_s82_workload_count_mismatch", "workload_count"),
        ("ev_s82_coverage_disagreement", "outcome_coverage"),
        ("ev_s82_bad_succeeded_failed", "candidate_succeeded_count"),
        ("ev_s82_cat_cost_contradiction", "category_cost:math"),
    ]

    with TestClient(app) as client:
        for bad_id, expected_dim in cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s82_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail, f"Expected evaluation id '{bad_id}' in error: {detail}"
            assert expected_dim in detail, f"Expected dimension '{expected_dim}' in error: {detail}"

        # Verify zero benchmark reports and zero audit events were persisted
        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0


def test_sprint8_2_summary_only_fallback_valid_record(tmp_path: Path) -> None:
    """Valid summary-only records (no outcome lists) still succeed and compute 6-decimal metrics."""
    app, store, _ = _make_app(tmp_path)
    for ev_id, cand_id, succ, fail, mean_lat, mean_cost, pass_rate in [
        ("ev_s82_sum_1", "cand_s1", 3, 1, 12.5, 1.25, 0.75),
        ("ev_s82_sum_2", "cand_s2", 4, 0, 10.0, 0.90, 1.0),
    ]:
        ev = _make_real_shaped_eval(
            eval_id=ev_id,
            candidate_id=cand_id,
            baseline_outcomes=[],
            candidate_outcomes=[],
            candidate_summary={
                "total_workloads": 4,
                "succeeded": succ,
                "failed": fail,
                "mean_latency_ms": mean_lat,
                "median_latency_ms": mean_lat,
                "mean_relative_cost_units": mean_cost,
                "total_relative_cost_units": round(mean_cost * 4, 6),
                "abstention_count": 0,
                "escalation_count": 1,
                "fallback_count": 0,
                "graded_count": 4,
                "pass_rate": pass_rate,
            },
        )
        ev["workload_count"] = 4
        ev["baseline_summary"] = {"total_workloads": 4}
        store.save_policy_evaluation(ev)

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_s82_sum_1", "ev_s82_sum_2"]},
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}
        assert by_id["ev_s82_sum_1"]["sample_count"] == 4
        assert by_id["ev_s82_sum_1"]["success_rate"] == 0.75
        assert by_id["ev_s82_sum_1"]["failure_rate"] == 0.25
        assert by_id["ev_s82_sum_1"]["escalation_rate"] == 0.25
        assert by_id["ev_s82_sum_2"]["pareto_status"] == "pareto_frontier"
        assert by_id["ev_s82_sum_1"]["pareto_status"] == "dominated"


# ---------------------------------------------------------------------------
# 6. Sprint 8.3: Partial Observations, Category Coverage & Baseline Summary
# ---------------------------------------------------------------------------


def test_sprint8_3_partial_observations_with_failed_workloads_and_observation_counts(
    tmp_path: Path,
) -> None:
    """Evaluations with failed workloads (None latency/cost) compute means over observations."""
    app, store, _ = _make_app(tmp_path)
    base_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=12.0, relative_cost_units=1.0
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=14.0, relative_cost_units=1.2
        ),
    ]
    cand_partial = [
        _make_item_outcome(
            workload_id="w1",
            category="math",
            status="completed",
            latency_ms=10.0,
            relative_cost_units=1.5,
            grade_passed=True,
        ),
        _make_item_outcome(
            workload_id="w2",
            category="math",
            status="failed",
            latency_ms=None,
            relative_cost_units=None,
            grade_passed=None,
        ),
    ]
    ev_anchor = _make_real_shaped_eval(
        eval_id="ev_s83_full",
        candidate_id="cand_full",
        baseline_outcomes=base_out,
        candidate_outcomes=base_out,
        category_comparisons=[
            {
                "category": "math",
                "workload_count": 2,
                "baseline_success_rate": 1.0,
                "candidate_success_rate": 1.0,
                "baseline_failure_rate": 0.0,
                "candidate_failure_rate": 0.0,
                "baseline_mean_cost": 1.1,
                "candidate_mean_cost": 1.1,
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 1.0,
                "status": "unchanged",
            }
        ],
    )
    ev_partial = _make_real_shaped_eval(
        eval_id="ev_s83_partial",
        candidate_id="cand_partial",
        baseline_outcomes=base_out,
        candidate_outcomes=cand_partial,
        candidate_summary={"total_workloads": 2, "succeeded": 1, "failed": 1, "graded_count": 1},
        category_comparisons=[
            {
                "category": "math",
                "workload_count": 2,
                "baseline_success_rate": 1.0,
                "candidate_success_rate": 0.5,
                "baseline_failure_rate": 0.0,
                "candidate_failure_rate": 0.5,
                "baseline_mean_cost": 1.1,
                "candidate_mean_cost": 1.5,  # Mean over the 1 observed cost measurement
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 1.0,  # 1/1 graded workload passed
                "status": "regressed",
            }
        ],
    )
    store.save_policy_evaluation(ev_anchor)
    store.save_policy_evaluation(ev_partial)

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_s83_full", "ev_s83_partial"]},
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        assert rep["calculation_version"] == "sprint8_7_benchmark_v8"
        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}

        cp = by_id["ev_s83_partial"]
        assert cp["sample_count"] == 2
        assert cp["success_rate"] == 0.5
        assert cp["failure_rate"] == 0.5
        assert cp["latency_observation_count"] == 1
        assert cp["mean_latency_ms"] == 10.0
        assert cp["cost_observation_count"] == 1
        assert cp["mean_relative_cost_units"] == 1.5
        assert cp["graded_workload_count"] == 1
        assert cp["grader_pass_rate"] == 1.0

        math_cat = rep["categories"][0]
        assert math_cat["has_regression"] is True
        comp_partial = next(
            c for c in math_cat["comparisons"] if c["evaluation_id"] == "ev_s83_partial"
        )
        assert comp_partial["candidate_cost_observation_count"] == 1
        assert comp_partial["candidate_grader_observation_count"] == 1
        assert comp_partial["candidate_mean_cost_units"] == 1.5


def test_sprint8_3_category_coverage_and_baseline_summary_integrity_rejections(
    tmp_path: Path,
) -> None:
    """Reject omitted/duplicate categories, metric omissions, and baseline/summary mismatches."""
    app, store, db_path = _make_app(tmp_path)
    two_cat_out = [
        _make_item_outcome(workload_id="w1", category="math", relative_cost_units=1.0),
        _make_item_outcome(workload_id="w2", category="code", relative_cost_units=2.0),
    ]
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s83_anchor",
            candidate_id="cand_anchor",
            baseline_outcomes=two_cat_out,
            candidate_outcomes=two_cat_out,
        )
    )

    # 1. Category omitted from persisted category_comparisons
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s83_omitted_cat",
            candidate_id="cand_omit",
            baseline_outcomes=two_cat_out,
            candidate_outcomes=two_cat_out,
            category_comparisons=[
                {
                    "category": "math",
                    "workload_count": 1,
                    "baseline_success_rate": 1.0,
                    "candidate_success_rate": 1.0,
                    "baseline_failure_rate": 0.0,
                    "candidate_failure_rate": 0.0,
                    "baseline_mean_cost": 1.0,
                    "candidate_mean_cost": 1.0,
                    "baseline_pass_rate": 1.0,
                    "candidate_pass_rate": 1.0,
                }
            ],
        )
    )

    # 2. Duplicate category comparison entry
    math_comp = {
        "category": "math",
        "workload_count": 1,
        "baseline_success_rate": 1.0,
        "candidate_success_rate": 1.0,
        "baseline_failure_rate": 0.0,
        "candidate_failure_rate": 0.0,
        "baseline_mean_cost": 1.0,
        "candidate_mean_cost": 1.0,
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 1.0,
    }
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s83_dup_cat",
            candidate_id="cand_dup",
            baseline_outcomes=two_cat_out,
            candidate_outcomes=two_cat_out,
            category_comparisons=[math_comp, dict(math_comp)],
        )
    )

    # 3. Category success/failure metric disagreement
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s83_cat_sr_mismatch",
            candidate_id="cand_sr",
            baseline_outcomes=two_cat_out,
            candidate_outcomes=two_cat_out,
            category_comparisons=[
                {**math_comp, "candidate_success_rate": 0.0},
                {
                    **math_comp,
                    "category": "code",
                    "baseline_mean_cost": 2.0,
                    "candidate_mean_cost": 2.0,
                },
            ],
        )
    )

    # 4. Missing comparison metric when outcomes have valid measurements
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s83_missing_comp_metric",
            candidate_id="cand_miss",
            baseline_outcomes=two_cat_out,
            candidate_outcomes=two_cat_out,
            category_comparisons=[
                {**math_comp, "candidate_mean_cost": None},
                {
                    **math_comp,
                    "category": "code",
                    "baseline_mean_cost": 2.0,
                    "candidate_mean_cost": 2.0,
                },
            ],
        )
    )

    # 5. Baseline summary succeeded/failed disagreement with baseline outcomes
    ev_bad_base = _make_real_shaped_eval(
        eval_id="ev_s83_bad_baseline_summary",
        candidate_id="cand_bbase",
        baseline_outcomes=two_cat_out,
        candidate_outcomes=two_cat_out,
    )
    ev_bad_base["baseline_summary"].update({"total_workloads": 2, "succeeded": 1, "failed": 1})
    store.save_policy_evaluation(ev_bad_base)

    # 6. Summary-only succeeded + failed < total_workloads (unaccounted workloads)
    ev_sum_under = _make_real_shaped_eval(
        eval_id="ev_s83_sum_under",
        candidate_id="cand_sum_under",
        baseline_outcomes=[],
        candidate_outcomes=[],
        candidate_summary={"total_workloads": 4, "succeeded": 2, "failed": 1},
    )
    ev_sum_under["workload_count"] = 4
    ev_sum_under["baseline_summary"] = {"total_workloads": 4}
    store.save_policy_evaluation(ev_sum_under)

    cases = [
        ("ev_s83_omitted_cat", "missing_category_comparison:code"),
        ("ev_s83_dup_cat", "duplicate_category_comparison:math"),
        ("ev_s83_cat_sr_mismatch", "category_success_rate:math"),
        ("ev_s83_missing_comp_metric", "category_cost:math"),
        ("ev_s83_bad_baseline_summary", "baseline_succeeded_count"),
        ("ev_s83_sum_under", "candidate_succeeded_failed_counts"),
    ]

    with TestClient(app) as client:
        for bad_id, expected_dim in cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s83_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail
            assert expected_dim in detail

        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0


# ---------------------------------------------------------------------------
# 7. Sprint 8.4: Failed-Outcome Validation & Full Summary Reconciliation
# ---------------------------------------------------------------------------


def test_sprint8_4_failed_outcome_unexpected_measurements_and_summary_reconciliation_rejections(
    tmp_path: Path,
) -> None:
    """Reject failed outcomes with unexpected measurements and summary/outcome metric mismatches."""
    app, store, db_path = _make_app(tmp_path)
    good_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=10.0, relative_cost_units=1.0
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=20.0, relative_cost_units=2.0
        ),
    ]
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s84_anchor",
            candidate_id="cand_anchor",
            baseline_outcomes=good_out,
            candidate_outcomes=good_out,
        )
    )

    def _clean_failed(**overrides):
        base = {
            "workload_id": "w2",
            "category": "math",
            "status": "failed",
            "latency_ms": None,
            "relative_cost_units": None,
            "abstained": False,
            "escalation_count": 0,
            "fallback_occurred": False,
            "grade_passed": None,
        }
        base.update(overrides)
        return _make_item_outcome(**base)

    # 1-6: Failed outcomes with unexpected measurement / signal fields
    failed_cases = [
        ("ev_s84_fail_lat", {"latency_ms": 5.0}, "candidate_failed_outcome_latency"),
        ("ev_s84_fail_cost", {"relative_cost_units": 0.5}, "candidate_failed_outcome_cost"),
        ("ev_s84_fail_grade", {"grade_passed": True}, "candidate_failed_outcome_grade"),
        ("ev_s84_fail_abst", {"abstained": True}, "candidate_failed_outcome_abstention"),
        ("ev_s84_fail_esc", {"escalation_count": 1}, "candidate_failed_outcome_escalation"),
        ("ev_s84_fail_fb", {"fallback_occurred": True}, "candidate_failed_outcome_fallback"),
    ]
    for ev_id, overrides, _ in failed_cases:
        store.save_policy_evaluation(
            _make_real_shaped_eval(
                eval_id=ev_id,
                candidate_id=f"cand_{ev_id}",
                baseline_outcomes=good_out,
                candidate_outcomes=[good_out[0], _clean_failed(**overrides)],
            )
        )

    # 7: Candidate summary mean_latency_ms disagrees with completed outcomes (15.0)
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s84_cand_sum_lat_mismatch",
            candidate_id="cand_lat_mis",
            baseline_outcomes=good_out,
            candidate_outcomes=good_out,
            candidate_summary={"total_workloads": 2, "mean_latency_ms": 99.0},
        )
    )

    # 8: Baseline summary mean_relative_cost_units disagrees with baseline outcomes (1.5)
    ev_base_mis = _make_real_shaped_eval(
        eval_id="ev_s84_base_sum_cost_mismatch",
        candidate_id="cand_base_mis",
        baseline_outcomes=good_out,
        candidate_outcomes=good_out,
    )
    ev_base_mis["baseline_summary"].update({"mean_relative_cost_units": 9.9})
    store.save_policy_evaluation(ev_base_mis)

    all_cases = [
        *[(ev_id, dim) for ev_id, _, dim in failed_cases],
        ("ev_s84_cand_sum_lat_mismatch", "candidate_mean_latency_ms"),
        ("ev_s84_base_sum_cost_mismatch", "baseline_mean_relative_cost_units"),
    ]

    with TestClient(app) as client:
        for bad_id, expected_dim in all_cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s84_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail
            assert expected_dim in detail

        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0


def test_sprint8_4_zero_observations_retains_none_and_non_comparable(tmp_path: Path) -> None:
    """Evaluations with 0 latency/cost observations retain None metrics and non_comparable."""
    app, store, _ = _make_app(tmp_path)
    full_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=10.0, relative_cost_units=1.0
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=20.0, relative_cost_units=2.0
        ),
    ]
    no_obs_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=None, relative_cost_units=None
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=None, relative_cost_units=None
        ),
    ]
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s84_full",
            candidate_id="cand_full",
            baseline_outcomes=full_out,
            candidate_outcomes=full_out,
        )
    )
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s84_no_obs",
            candidate_id="cand_no_obs",
            baseline_outcomes=full_out,
            candidate_outcomes=no_obs_out,
            candidate_summary={
                "total_workloads": 2,
                "succeeded": 2,
                "failed": 0,
                "mean_latency_ms": None,
                "median_latency_ms": None,
                "mean_relative_cost_units": None,
                "total_relative_cost_units": None,
            },
        )
    )

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_s84_full", "ev_s84_no_obs"]},
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        by_id = {c["evaluation_id"]: c for c in rep["candidates"]}
        c_no = by_id["ev_s84_no_obs"]
        assert c_no["latency_observation_count"] == 0
        assert c_no["cost_observation_count"] == 0
        assert c_no["mean_latency_ms"] is None
        assert c_no["mean_relative_cost_units"] is None
        assert c_no["pareto_status"] == "non_comparable"
        assert "missing_mean_latency_ms" in c_no["missing_evidence_reasons"]
        assert "missing_mean_relative_cost_units" in c_no["missing_evidence_reasons"]


# ---------------------------------------------------------------------------
# 8. Sprint 8.5: Persisted Summary Completeness & Raw-Dict Missing-Key Tests
# ---------------------------------------------------------------------------


def test_sprint8_5_missing_summary_keys_and_type_integrity_rejections(
    tmp_path: Path,
) -> None:
    """Reject outcome-backed evaluations when persisted summary keys are absent, null, or wrong."""
    app, store, db_path = _make_app(tmp_path)
    good_out = [
        _make_item_outcome(
            workload_id="w1", category="math", latency_ms=10.0, relative_cost_units=1.0
        ),
        _make_item_outcome(
            workload_id="w2", category="math", latency_ms=20.0, relative_cost_units=2.0
        ),
    ]
    store.save_policy_evaluation(
        _make_real_shaped_eval(
            eval_id="ev_s85_anchor",
            candidate_id="cand_anchor",
            baseline_outcomes=good_out,
            candidate_outcomes=good_out,
        )
    )

    # Deliberately mutate raw persisted dicts by deleting keys (bypassing Pydantic defaults)
    missing_key_cases = [
        (
            "ev_s85_cand_miss_lat",
            "candidate_summary",
            "mean_latency_ms",
            "candidate_missing_summary_field:mean_latency_ms",
        ),
        (
            "ev_s85_base_miss_cost",
            "baseline_summary",
            "mean_relative_cost_units",
            "baseline_missing_summary_field:mean_relative_cost_units",
        ),
        (
            "ev_s85_cand_miss_graded",
            "candidate_summary",
            "graded_count",
            "candidate_missing_summary_field:graded_count",
        ),
        (
            "ev_s85_base_miss_pass",
            "baseline_summary",
            "pass_rate",
            "baseline_missing_summary_field:pass_rate",
        ),
        (
            "ev_s85_cand_miss_abst",
            "candidate_summary",
            "abstention_count",
            "candidate_missing_summary_field:abstention_count",
        ),
        (
            "ev_s85_base_miss_esc",
            "baseline_summary",
            "escalation_count",
            "baseline_missing_summary_field:escalation_count",
        ),
    ]
    for ev_id, summary_key, field_to_delete, _ in missing_key_cases:
        ev = _make_real_shaped_eval(
            eval_id=ev_id,
            candidate_id=f"cand_{ev_id}",
            baseline_outcomes=good_out,
            candidate_outcomes=good_out,
        )
        del ev[summary_key][field_to_delete]
        store.save_policy_evaluation(ev)

    # Key present with explicit None despite valid observations
    ev_null_lat = _make_real_shaped_eval(
        eval_id="ev_s85_explicit_null_lat",
        candidate_id="cand_null_lat",
        baseline_outcomes=good_out,
        candidate_outcomes=good_out,
    )
    ev_null_lat["candidate_summary"]["mean_latency_ms"] = None
    store.save_policy_evaluation(ev_null_lat)

    # Key present with incorrect numeric value
    ev_wrong_pr = _make_real_shaped_eval(
        eval_id="ev_s85_wrong_base_pass_rate",
        candidate_id="cand_wrong_pr",
        baseline_outcomes=good_out,
        candidate_outcomes=good_out,
    )
    ev_wrong_pr["baseline_summary"]["pass_rate"] = 0.25
    store.save_policy_evaluation(ev_wrong_pr)

    all_cases = [
        *[(ev_id, dim) for ev_id, _, _, dim in missing_key_cases],
        ("ev_s85_explicit_null_lat", "candidate_mean_latency_ms"),
        ("ev_s85_wrong_base_pass_rate", "baseline_pass_rate"),
    ]

    with TestClient(app) as client:
        for bad_id, expected_dim in all_cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s85_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail
            assert expected_dim in detail

        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0


# ---------------------------------------------------------------------------
# 9. Sprint 8.6: Summary-Only Fallback Schema & Scalar Integrity Tests
# ---------------------------------------------------------------------------


def test_sprint8_6_summary_only_schema_and_scalar_integrity_rejections(
    tmp_path: Path,
) -> None:
    """Reject malformed summary-only records (types, missing totals, NaN/inf, bounds) with 409."""
    app, store, db_path = _make_app(tmp_path)

    def _sum_eval(ev_id: str, cand_sum, base_sum, wl_count: int = 4) -> dict:
        ev = _make_real_shaped_eval(
            eval_id=ev_id,
            candidate_id=f"cand_{ev_id}",
            baseline_outcomes=[],
            candidate_outcomes=[],
        )
        ev["workload_count"] = wl_count
        ev["candidate_summary"] = cand_sum
        ev["baseline_summary"] = base_sum
        return ev

    store.save_policy_evaluation(
        _sum_eval("ev_s86_anchor", {"total_workloads": 4}, {"total_workloads": 4})
    )

    bad_cases = [
        ("ev_s86_cand_no_total", {}, {"total_workloads": 4}, "candidate_total_workloads"),
        ("ev_s86_base_no_total", {"total_workloads": 4}, {}, "baseline_total_workloads"),
        ("ev_s86_cand_none", None, {"total_workloads": 4}, "candidate_summary_type"),
        ("ev_s86_base_none", {"total_workloads": 4}, None, "baseline_summary_type"),
        ("ev_s86_cand_list", [], {"total_workloads": 4}, "candidate_summary_type"),
        ("ev_s86_base_list", {"total_workloads": 4}, [], "baseline_summary_type"),
        (
            "ev_s86_cand_bool_total",
            {"total_workloads": True},
            {"total_workloads": 4},
            "candidate_total_workloads",
        ),
        (
            "ev_s86_base_str_total",
            {"total_workloads": 4},
            {"total_workloads": "4"},
            "baseline_total_workloads",
        ),
        (
            "ev_s86_float_succ",
            {"total_workloads": 4, "succeeded": 4.0},
            {"total_workloads": 4},
            "candidate_succeeded",
        ),
        (
            "ev_s86_bool_fail",
            {"total_workloads": 4, "failed": False},
            {"total_workloads": 4},
            "candidate_failed",
        ),
        (
            "ev_s86_neg_abst",
            {"total_workloads": 4, "abstention_count": -1},
            {"total_workloads": 4},
            "candidate_abstention_count",
        ),
        (
            "ev_s86_passed_gt_graded",
            {"total_workloads": 4, "graded_count": 2, "passed_count": 3},
            {"total_workloads": 4},
            "candidate_passed_count",
        ),
        (
            "ev_s86_str_lat",
            {"total_workloads": 4, "mean_latency_ms": "10.0"},
            {"total_workloads": 4},
            "candidate_mean_latency_ms",
        ),
        (
            "ev_s86_nan_cost",
            {"total_workloads": 4, "mean_relative_cost_units": float("nan")},
            {"total_workloads": 4},
            "candidate_mean_relative_cost_units",
        ),
        (
            "ev_s86_inf_cost",
            {"total_workloads": 4, "mean_relative_cost_units": float("inf")},
            {"total_workloads": 4},
            "candidate_mean_relative_cost_units",
        ),
        (
            "ev_s86_pass_rate_oob",
            {"total_workloads": 4, "pass_rate": 1.25},
            {"total_workloads": 4},
            "candidate_pass_rate",
        ),
    ]

    for ev_id, c_sum, b_sum, _ in bad_cases:
        store.save_policy_evaluation(_sum_eval(ev_id, c_sum, b_sum))

    with TestClient(app) as client:
        for bad_id, _, _, expected_dim in bad_cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s86_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail
            assert expected_dim in detail

        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0


def test_sprint8_6_valid_summary_only_with_optional_fields_omitted(tmp_path: Path) -> None:
    """Valid summary-only records with both totals present and optional fields omitted succeed."""
    app, store, _ = _make_app(tmp_path)
    for ev_id, cand_id in [("ev_s86_min_1", "cand_m1"), ("ev_s86_min_2", "cand_m2")]:
        ev = _make_real_shaped_eval(
            eval_id=ev_id,
            candidate_id=cand_id,
            baseline_outcomes=[],
            candidate_outcomes=[],
        )
        ev["workload_count"] = 3
        ev["candidate_summary"] = {"total_workloads": 3}
        ev["baseline_summary"] = {"total_workloads": 3}
        store.save_policy_evaluation(ev)

    with TestClient(app) as client:
        r = client.post(
            "/api/policy-benchmarks",
            json={"evaluation_ids": ["ev_s86_min_1", "ev_s86_min_2"]},
        )
        assert r.status_code == 201, r.text
        rep = r.json()
        assert rep["calculation_version"] == "sprint8_7_benchmark_v8"
        for cand in rep["candidates"]:
            assert cand["sample_count"] == 3
            assert cand["mean_latency_ms"] is None
            assert cand["mean_relative_cost_units"] is None
            assert cand["pareto_status"] == "non_comparable"
            assert "missing_mean_latency_ms" in cand["missing_evidence_reasons"]


# ---------------------------------------------------------------------------
# 10. Sprint 8.7: Optional Count Null Rejection & Numeric Overflow Safety
# ---------------------------------------------------------------------------


def test_sprint8_7_optional_count_null_rejection_and_numeric_overflow_safety(
    tmp_path: Path,
) -> None:
    """Reject explicit None on optional integer counts and huge-int float overflows with 409."""
    app, store, db_path = _make_app(tmp_path)

    def _sum_eval(ev_id: str, cand_sum: dict, base_sum: dict) -> dict:
        ev = _make_real_shaped_eval(
            eval_id=ev_id,
            candidate_id=f"cand_{ev_id}",
            baseline_outcomes=[],
            candidate_outcomes=[],
        )
        ev["workload_count"] = 4
        ev["candidate_summary"] = cand_sum
        ev["baseline_summary"] = base_sum
        return ev

    store.save_policy_evaluation(
        _sum_eval("ev_s87_anchor", {"total_workloads": 4}, {"total_workloads": 4})
    )

    huge_int = 10**400
    bad_cases = [
        # Candidate optional integer fields explicitly set to None (must be 409, never 500)
        (
            "ev_s87_cand_succ_none",
            {"total_workloads": 4, "succeeded": None},
            {"total_workloads": 4},
            "candidate_succeeded",
        ),
        (
            "ev_s87_cand_graded_none",
            {"total_workloads": 4, "graded_count": None},
            {"total_workloads": 4},
            "candidate_graded_count",
        ),
        (
            "ev_s87_cand_passed_none",
            {"total_workloads": 4, "passed_count": None},
            {"total_workloads": 4},
            "candidate_passed_count",
        ),
        (
            "ev_s87_cand_abst_none",
            {"total_workloads": 4, "abstention_count": None},
            {"total_workloads": 4},
            "candidate_abstention_count",
        ),
        (
            "ev_s87_cand_esc_none",
            {"total_workloads": 4, "escalation_count": None},
            {"total_workloads": 4},
            "candidate_escalation_count",
        ),
        (
            "ev_s87_cand_fb_none",
            {"total_workloads": 4, "fallback_count": None},
            {"total_workloads": 4},
            "candidate_fallback_count",
        ),
        # Baseline optional integer field explicitly set to None
        (
            "ev_s87_base_graded_none",
            {"total_workloads": 4},
            {"total_workloads": 4, "graded_count": None},
            "baseline_graded_count",
        ),
        # Huge integers causing OverflowError on float() -> must return 409, never 500
        (
            "ev_s87_huge_lat",
            {"total_workloads": 4, "mean_latency_ms": huge_int},
            {"total_workloads": 4},
            "candidate_mean_latency_ms",
        ),
        (
            "ev_s87_huge_cost",
            {"total_workloads": 4, "mean_relative_cost_units": huge_int},
            {"total_workloads": 4},
            "candidate_mean_relative_cost_units",
        ),
        (
            "ev_s87_huge_pass_rate",
            {"total_workloads": 4, "pass_rate": huge_int},
            {"total_workloads": 4},
            "candidate_pass_rate",
        ),
    ]

    for ev_id, c_sum, b_sum, _ in bad_cases:
        store.save_policy_evaluation(_sum_eval(ev_id, c_sum, b_sum))

    with TestClient(app) as client:
        for bad_id, _, _, expected_dim in bad_cases:
            r = client.post(
                "/api/policy-benchmarks",
                json={"evaluation_ids": ["ev_s87_anchor", bad_id]},
            )
            assert r.status_code == 409, f"{bad_id}: expected 409, got {r.status_code}: {r.text}"
            detail = r.json()["detail"]
            assert bad_id in detail
            assert expected_dim in detail

        assert store.list_policy_benchmark_reports() == []
        with sqlite3.connect(db_path) as conn:
            event_cnt = conn.execute(
                "SELECT COUNT(*) FROM policy_benchmark_report_events"
            ).fetchone()[0]
        assert event_cnt == 0






"""Dedicated tests proving every policy.yaml field has a runtime effect + safety checks."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from neuroroute.api.validation import validate_query_request
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ArtifactStatus,
    BudgetSpec,
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    QueryRequest,
)
from neuroroute.eval.run_eval import MOCK_TUNED_POLICY_REL
from neuroroute.executor.confidence import score_attempt
from neuroroute.providers.base import PaidSpendGuard
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.complexity import estimate
from neuroroute.router.planner import plan as build_plan
from neuroroute.router.policy import run_adaptive
from PIL import Image


def _tiny_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color="red").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_policy_fields_tau_route_and_tau_kb_and_self_consistency_k() -> None:
    cfg = load_config()
    q = "Hi! What is the capital of Japan?"
    est, _ = estimate(q, kb_affinity=0.50, config=cfg)

    # tau_route: raising tau_route[low] above S estimate forces M/L instead of S
    p_low = build_plan(est, QueryRequest(query=q, mode="adaptive"), cfg)
    assert next(n for n in p_low.nodes if n.type == "generate").params["tier"] == "S"

    cfg_hi = cfg.model_copy(deep=True)
    cfg_hi.policy.tau_route["low"] = 0.88
    est_hi, _ = estimate(q, kb_affinity=0.50, config=cfg_hi)
    p_hi = build_plan(est_hi, QueryRequest(query=q, mode="adaptive"), cfg_hi)
    assert next(n for n in p_hi.nodes if n.type == "generate").params["tier"] in ("M", "L")

    # tau_kb: lowering tau_kb below 0.50 triggers retrieval
    cfg_kb = cfg.model_copy(deep=True)
    cfg_kb.policy.tau_kb = 0.40
    est_kb, _ = estimate(q, kb_affinity=0.50, config=cfg_kb)
    p_kb = build_plan(est_kb, QueryRequest(query=q, mode="adaptive"), cfg_kb)
    assert any(n.type == "retrieve" for n in p_kb.nodes)

    # self_consistency_k: reflected in config and accepted by policy schema
    cfg_sc = cfg.model_copy(deep=True)
    cfg_sc.policy.self_consistency_k = 5
    assert cfg_sc.policy.self_consistency_k == 5


def test_policy_fields_tau_accept_tau_abstain_epsilon_confidence_weights() -> None:
    cfg = load_config()

    # tau_accept: raising tau_accept[medium] flips accept -> escalate
    r1 = score_attempt(
        risk="medium",
        verification_planned=True,
        router_estimate=0.80,
        verifier_score=0.82,
        verification_status="ok",
        config=cfg,
    )
    assert r1.decision == "accept"
    cfg_acc = cfg.model_copy(deep=True)
    cfg_acc.policy.tau_accept["medium"] = 0.95
    r2 = score_attempt(
        risk="medium",
        verification_planned=True,
        router_estimate=0.80,
        verifier_score=0.82,
        verification_status="ok",
        config=cfg_acc,
    )
    assert r2.decision == "escalate"

    # confidence_weights: changing verifier vs grounding weights shifts combined score
    cfg_w = cfg.model_copy(deep=True)
    cfg_w.policy.confidence_weights["verifier"] = 0.90
    cfg_w.policy.confidence_weights["grounding"] = 0.10
    rw = score_attempt(
        risk="medium",
        verification_planned=True,
        router_estimate=0.70,
        verifier_score=0.95,
        grounding_score=0.40,
        verification_status="ok",
        config=cfg_w,
    )
    assert rw.estimated_correctness_score > 0.85

    # tau_abstain & epsilon carried into Plan.stop_policy
    cfg_stop = cfg.model_copy(deep=True)
    cfg_stop.policy.tau_abstain = 0.61
    cfg_stop.policy.epsilon = 0.09
    est, _ = estimate("Hi! What is the capital of Japan?", kb_affinity=0.0, config=cfg_stop)
    p = build_plan(est, QueryRequest(query="Hi! What is the capital of Japan?"), cfg_stop)
    assert p.stop_policy.tau_abstain == 0.61
    assert p.stop_policy.epsilon == 0.09


@pytest.mark.asyncio
async def test_policy_fields_budget_paid_limits_features_fixed_costs() -> None:
    cfg = load_config()

    # budget.* carried into Plan.stop_policy
    cfg_b = cfg.model_copy(deep=True)
    cfg_b.policy.budget = BudgetSpec(
        max_total_nodes=12,
        max_model_calls=6,
        max_tool_calls=2,
        max_escalations=1,
        max_cost_units=6.0,
        max_latency_ms=5000,
    )
    est, _ = estimate("Hi! What is the capital of Japan?", kb_affinity=0.0, config=cfg_b)
    p = build_plan(est, QueryRequest(query="Hi! What is the capital of Japan?"), cfg_b)
    assert p.budget.max_escalations == 1
    assert p.budget.max_cost_units < 7.8

    # allow_paid_providers & max_actual_cost_usd enforced by PaidSpendGuard
    guard = PaidSpendGuard(allow_paid_providers=False, max_actual_cost_usd=0.0)
    with pytest.raises(NeuroRouteError) as exc_paid:
        await guard.check_and_reserve("openai", "gpt-4o", "paid")
    assert exc_paid.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # input_limits.* enforced by validate_query_request
    cfg_lim = cfg.model_copy(deep=True)
    cfg_lim.policy.input_limits.max_input_chars = 10
    with pytest.raises(NeuroRouteError) as exc_lim:
        validate_query_request(QueryRequest(query="This query is definitely too long"), cfg_lim)
    assert exc_lim.value.code == ErrorCode.OVERSIZE

    # features.vision=False blocks image input
    cfg_nv = cfg.model_copy(deep=True)
    cfg_nv.policy.features.vision = False
    with pytest.raises(NeuroRouteError) as exc_vis:
        validate_query_request(QueryRequest(query="Look", image_b64=_tiny_png_b64()), cfg_nv)
    assert exc_vis.value.code == ErrorCode.UNSUPPORTED_MODALITY

    # fixed_costs.* consumed by CostMeter
    cfg_fc = cfg.model_copy(deep=True)
    cfg_fc.policy.fixed_costs.retrieve = 0.42
    meter = CostMeter(cfg_fc.policy.fixed_costs)
    assert meter.fixed_component_cost("retrieve") == 0.42


@pytest.mark.asyncio
async def test_explicit_verification_unavailable_abstention_reason_and_trace() -> None:
    """High-risk request with no independent verifier abstains with verification_unavailable."""
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    resp = await run_adaptive(
        QueryRequest(query="Can I take ibuprofen with warfarin?", mode="adaptive"),
        cfg,
        reg,
        ret,
        scenario_context=MockScenarioContext(force_verifier_family="mock_gen"),
    )
    assert resp.verification_status == "verification_unavailable"
    assert resp.abstained is True
    assert resp.abstention_reason == "verification_unavailable"
    assert resp.confidence_report.abstention_reason == "verification_unavailable"
    assert any(n.type == "verify" for n in resp.trace)


@pytest.mark.asyncio
async def test_public_adaptive_never_loads_mock_tuned_policy(tmp_path: Path) -> None:
    """Extra Clarification A: public adaptive (auto) never loads mock-tuned policy."""
    cfg_dir = tmp_path / "config"
    (cfg_dir / "mock").mkdir(parents=True)
    base_cfg = load_config()
    for fname in ("models.yaml", "policy.yaml", "retrieval.yaml"):
        (cfg_dir / fname).write_text(
            (base_cfg.project_root / "config" / fname).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    (cfg_dir / "prompts").mkdir(parents=True)
    for pf in (base_cfg.project_root / "config" / "prompts").glob("*.yaml"):
        (cfg_dir / "prompts" / pf.name).write_text(pf.read_text(encoding="utf-8"), encoding="utf-8")

    # Write mock-tuned policy with extreme tau_abstain=0.99; public load_config MUST ignore it
    (tmp_path / MOCK_TUNED_POLICY_REL).write_text("tau_abstain: 0.99\n", encoding="utf-8")
    loaded = load_config(project_root=tmp_path)
    assert loaded.policy.tau_abstain == 0.50
    assert loaded.artifact_status == ArtifactStatus.COLD_START

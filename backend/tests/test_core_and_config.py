"""Tests for config loading, artifact_policy, CostMeter, OracleRecord, and requirements."""

from __future__ import annotations

from pathlib import Path

import pytest
from neuroroute.core.config import ModelTierConfig, load_config
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ArtifactError,
    ArtifactPolicy,
    ArtifactStatus,
    NodeResult,
    OracleRecord,
    PlanNode,
)
from pydantic import ValidationError


def test_config_loads_and_validates() -> None:
    cfg = load_config()
    assert cfg.policy.tau_route["low"] == 0.70
    assert cfg.policy.tau_accept["high"] == 0.88
    assert cfg.policy.allow_paid_providers is False
    assert cfg.policy.max_actual_cost_usd == 0.0
    assert cfg.policy.features.vision is True
    assert cfg.policy.features.asr is False
    assert "S" in cfg.models.tiers
    assert "V" in cfg.models.mock_tiers


def test_artifact_policy_modes(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "models.yaml").write_text("tiers: {}\nmock_tiers: {}\n", encoding="utf-8")
    (cfg_dir / "policy.yaml").write_text("tau_abstain: 0.50\n", encoding="utf-8")
    (cfg_dir / "retrieval.yaml").write_text("tau_kb: 0.55\n", encoding="utf-8")

    # AUTO with no tuned policy -> cold_start
    c_auto = load_config(project_root=tmp_path, artifact_policy=ArtifactPolicy.AUTO)
    assert c_auto.artifact_status == ArtifactStatus.COLD_START

    # NEVER -> ignored_by_policy
    c_never = load_config(project_root=tmp_path, artifact_policy=ArtifactPolicy.NEVER)
    assert c_never.artifact_status == ArtifactStatus.IGNORED_BY_POLICY

    # REQUIRED with missing policy.tuned.yaml -> typed ArtifactError
    with pytest.raises(ArtifactError):
        load_config(project_root=tmp_path, artifact_policy=ArtifactPolicy.REQUIRED)

    # Now create policy.tuned.yaml -> REQUIRED loads it, NEVER still ignores it
    (cfg_dir / "policy.tuned.yaml").write_text("tau_abstain: 0.42\n", encoding="utf-8")
    c_req = load_config(project_root=tmp_path, artifact_policy=ArtifactPolicy.REQUIRED)
    assert c_req.artifact_status == ArtifactStatus.TUNED_POLICY
    assert c_req.policy.tau_abstain == 0.42

    c_never_2 = load_config(project_root=tmp_path, artifact_policy=ArtifactPolicy.NEVER)
    assert c_never_2.artifact_status == ArtifactStatus.IGNORED_BY_POLICY
    assert c_never_2.policy.tau_abstain == 0.50


def test_cost_meter_diamond_dag_and_cache_hit() -> None:
    meter = CostMeter()
    tier = ModelTierConfig(
        provider="mock",
        model_id="mock-m",
        family="mock_gen",
        billing="free",
        cost_units_per_1k_in=0.6,
        cost_units_per_1k_out=1.8,
    )
    cu = meter.llm_cost_units(1000, 500, tier)
    assert cu == pytest.approx(1.5)

    # Diamond DAG: n1 (100ms) -> n2 (300ms) & n3 (150ms) -> n4 (200ms)
    # Critical path = 100 + 300 + 200 = 600ms (not sum 750ms)
    plan_nodes = [
        PlanNode(id="n1", type="retrieve", component="retriever:zentara_kb"),
        PlanNode(id="n2", type="generate", component="llm:M", depends_on=["n1"]),
        PlanNode(id="n3", type="tool_call", component="tool:calculator", depends_on=["n1"]),
        PlanNode(id="n4", type="verify", component="llm:V", depends_on=["n2", "n3"]),
    ]
    n1 = NodeResult(
        node_id="n1",
        type="retrieve",
        component="retriever:zentara_kb",
        cost_units=0.05,
        original_inference_latency_ms=100.0,
        node_wall_clock_ms=10.0,
    )
    n2 = meter.apply_cache_hit_accounting(
        NodeResult(
            node_id="n2",
            type="generate",
            component="llm:M",
            tokens_in=1000,
            tokens_out=500,
            cost_units=1.5,
            cache_hit=True,
            original_inference_latency_ms=300.0,
            cache_lookup_latency_ms=2.0,
            node_wall_clock_ms=2.0,
            provider="mock",
        )
    )
    n3 = NodeResult(
        node_id="n3",
        type="tool_call",
        component="tool:calculator",
        cost_units=0.01,
        original_inference_latency_ms=150.0,
        node_wall_clock_ms=1.0,
    )
    n4 = NodeResult(
        node_id="n4",
        type="verify",
        component="llm:V",
        tokens_in=200,
        tokens_out=50,
        cost_units=0.21,
        original_inference_latency_ms=200.0,
        node_wall_clock_ms=5.0,
        provider="mock",
    )

    assert n2.actual_provider_cost is not None
    assert n2.actual_provider_cost.amount == 0.0
    assert n2.cost_units == 1.5
    assert n2.avoided_cost_units == 1.5

    totals = meter.summarize(
        [n1, n2, n3, n4],
        request_wall_clock_ms=18.0,
        attempt_dags=[plan_nodes],
    )
    assert totals.attempt_critical_path_latency_ms == [600.0]
    assert totals.accumulated_attempt_latency_ms == 600.0
    assert totals.relative_cost_units == pytest.approx(1.77)
    assert totals.avoided_cost_units == pytest.approx(1.5)
    assert totals.cache_hits == 1


def test_oracle_record_validation_and_distinct_ids() -> None:
    common = dict(
        case_id="case_001",
        query="What is the refund window for Zentara Pro?",
        group_id="refund_pro",
        split="train",
        tier="L",
        evaluation_config_id="cfg_v1",
        correct=True,
        outcome="correct_answer",
        cost_units=1.2,
        latency_ms=950.0,
        tokens_in=100,
        tokens_out=50,
        provenance="deterministic_gold",
        provider_mode="live",
        dataset_version="ds_v1",
    )
    r_direct = OracleRecord(route_variant="L_direct", retrieval_used=False, **common)
    r_ret = OracleRecord(route_variant="L_retrieval", retrieval_used=True, **common)
    assert r_direct.record_id != r_ret.record_id

    # Malformed: mock provider_mode with deterministic_gold provenance must fail (12AP)
    with pytest.raises(ValidationError):
        OracleRecord(
            route_variant="L_direct",
            **{**common, "provider_mode": "mock", "provenance": "deterministic_gold"},
        )

    # Malformed: abstention with correct=True must fail
    with pytest.raises(ValidationError):
        OracleRecord(
            route_variant="L_direct",
            **{**common, "outcome": "appropriate_abstention", "correct": True},
        )


def test_default_requirements_has_no_torch_or_sentence_transformers() -> None:
    cfg = load_config()
    req_text = (cfg.project_root / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in req_text
    assert "sentence-transformers" not in req_text

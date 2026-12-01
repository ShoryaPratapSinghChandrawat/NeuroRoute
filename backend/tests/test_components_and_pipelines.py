"""Tests for verifier JSON repair, family independence, modalities, and fixed pipelines."""

from __future__ import annotations

import pytest
from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.components.retriever import HybridRetriever
from neuroroute.components.verifier import parse_verifier_json, run_verify
from neuroroute.core.config import load_config
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    QueryRequest,
)
from neuroroute.providers.registry import ProviderRegistry


def test_verifier_json_parser_repairs_malformed() -> None:
    fenced = '```json\n{"verdict": "supported", "score": 0.91, "issues": [],}\n```'
    p1 = parse_verifier_json(fenced)
    assert p1["verdict"] == "supported"
    assert p1["score"] == 0.91

    single_q = "Here is the result: {'verdict': 'unsupported', 'score': 0.2, 'issues': ['wrong']}"
    p2 = parse_verifier_json(single_q)
    assert p2["verdict"] == "unsupported"
    assert p2["score"] == 0.2

    garbage = "not json at all!!!"
    p3 = parse_verifier_json(garbage)
    assert p3["verdict"] == "uncertain"
    assert p3["score"] == 0.5


@pytest.mark.asyncio
async def test_same_family_verifier_unavailable_and_mock_simulated() -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    meter = CostMeter(cfg.policy.fixed_costs)

    # Distinct mock family (mock_gen vs mock_verifier) -> simulated_mock
    _, status_ok = await run_verify(
        reg,
        meter,
        node_id="v1",
        query="Test?",
        answer="Test answer",
        generator_resolved_family="mock_gen",
    )
    assert status_ok == "simulated_mock"

    # Simulated fallback to same family -> verification_unavailable (12AD)
    _, status_same = await run_verify(
        reg,
        meter,
        node_id="v2",
        query="Test?",
        answer="Test answer",
        generator_resolved_family="mock_gen",
        scenario_context=MockScenarioContext(force_verifier_family="mock_gen"),
    )
    assert status_same == "verification_unavailable"


@pytest.mark.asyncio
async def test_missing_input_and_unsupported_modality() -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )

    with pytest.raises(NeuroRouteError) as exc_img:
        await run_fixed_pipeline(
            QueryRequest(query="What is shown in this image?", mode="fixed_small"),
            cfg,
            reg,
            ret,
        )
    assert exc_img.value.code == ErrorCode.MISSING_INPUT

    with pytest.raises(NeuroRouteError) as exc_aud:
        await run_fixed_pipeline(
            QueryRequest(query="Transcribe", audio_b64="AAAA", mode="fixed_small"),
            cfg,
            reg,
            ret,
        )
    assert exc_aud.value.code == ErrorCode.UNSUPPORTED_MODALITY


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["fixed_small", "fixed_medium", "fixed_large", "fixed_max"])
async def test_all_fixed_modes_end_to_end_mock(mode: str) -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    resp = await run_fixed_pipeline(
        QueryRequest(query="What is the refund window for the Zentara Pro plan?", mode=mode),
        cfg,
        reg,
        ret,
    )
    assert resp.mode == mode
    assert resp.provider_mode == "mock"
    assert resp.answer
    assert resp.totals.relative_cost_units > 0
    assert resp.totals.accumulated_attempt_latency_ms > 0
    if mode == "fixed_max":
        assert resp.verification_status == "simulated_mock"
        assert len(resp.trace) == 3
    else:
        assert len(resp.trace) == 1

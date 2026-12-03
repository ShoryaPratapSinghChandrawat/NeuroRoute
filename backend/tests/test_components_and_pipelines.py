"""Tests for verifier JSON repair, family independence, modalities, and fixed pipelines."""

from __future__ import annotations

from pathlib import Path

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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["fixed_small", "fixed_medium", "fixed_large", "fixed_max", "static_rules"],
)
@pytest.mark.parametrize("failure_kind", ["failed_status", "empty_str", "whitespace", "exception"])
async def test_baselines_reject_failed_or_empty_generation_without_verifier(
    mode: str,
    failure_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """NR-CODEX-005: baselines abstain on failed/empty generation and skip verifier."""
    import neuroroute.baselines.fixed as fixed_mod
    import neuroroute.baselines.static_rules as sr_mod
    from neuroroute.baselines.static_rules import run_static_rules
    from neuroroute.core.schemas import NodeResult
    from neuroroute.providers.cache import ResponseCache

    cfg = load_config()
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c.db", enabled=False))
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    verify_calls = {"n": 0}

    async def _forbid_verify(*args, **kwargs):
        verify_calls["n"] += 1
        raise AssertionError("Verifier must not be called when generation failed/empty")

    async def _fake_generate(*args, **kwargs):
        if failure_kind == "exception":
            raise RuntimeError("upstream boom")
        if failure_kind == "failed_status":
            return NodeResult(
                node_id="gen_1",
                type="generate",
                component="llm:S",
                status="failed",
                error="provider failure",
                output={"answer": "should not be accepted"},
            )
        ans = "" if failure_kind == "empty_str" else "   \n\t  "
        return NodeResult(
            node_id="gen_1",
            type="generate",
            component="llm:S",
            status="done",
            output={"answer": ans, "self_report": 0.99},
        )

    monkeypatch.setattr(fixed_mod, "run_generate", _fake_generate)
    monkeypatch.setattr(fixed_mod, "run_verify", _forbid_verify)
    monkeypatch.setattr(sr_mod, "run_verify", _forbid_verify)

    # Use high-risk wording so static_rules exercises its verifier branch too
    query = "Provide medical dosage diagnosis advice for 2 + 2."
    req = QueryRequest(query=query, mode=mode)
    if mode == "static_rules":
        resp = await run_static_rules(req, cfg, reg, ret, strict_live=False)
    else:
        resp = await run_fixed_pipeline(req, cfg, reg, ret, strict_live=False)

    assert verify_calls["n"] == 0
    assert resp.abstained is True
    assert resp.confidence_report.decision == "abstain"
    assert resp.estimated_correctness_score == 0.0
    assert resp.abstention_reason == "below_tau_abstain"
    assert resp.answer == ""
    assert any(n.type == "generate" and n.status == "failed" for n in resp.trace)


@pytest.mark.asyncio
async def test_baselines_realtime_sse_emission_order_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """NR-CODEX-006: baselines emit plan_created/node_started/node_finished in real time."""
    import asyncio

    import neuroroute.baselines.fixed as fixed_mod
    from neuroroute.core.schemas import NodeResult
    from neuroroute.providers.cache import ResponseCache

    cfg = load_config()
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "sse.db", enabled=False))
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    gen_entered = asyncio.Event()
    allow_gen_finish = asyncio.Event()
    ver_entered = asyncio.Event()
    allow_ver_finish = asyncio.Event()

    async def _gated_generate(*args, **kwargs):
        gen_entered.set()
        await allow_gen_finish.wait()
        return NodeResult(
            node_id="gen_1",
            type="generate",
            component="llm:L",
            status="done",
            output={"answer": "Gated answer", "self_report": 0.9},
            resolved_model_family="mock-l",
        )

    async def _gated_verify(*args, **kwargs):
        ver_entered.set()
        await allow_ver_finish.wait()
        return (
            NodeResult(
                node_id="ver_1",
                type="verify",
                component="llm:V",
                status="done",
                output={"verdict": "supported", "score": 0.9},
                resolved_model_family="mock-v",
            ),
            "simulated_mock",
        )

    monkeypatch.setattr(fixed_mod, "run_generate", _gated_generate)
    monkeypatch.setattr(fixed_mod, "run_verify", _gated_verify)

    q: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)
    task = asyncio.create_task(
        run_fixed_pipeline(
            QueryRequest(query="Refund window?", mode="fixed_max"),
            cfg,
            reg,
            ret,
            event_queue=q,
        )
    )

    # Wait until generate starts, BEFORE generate finishes!
    await asyncio.wait_for(gen_entered.wait(), timeout=5.0)
    seen: list[str] = []
    while not q.empty():
        seen.append((await q.get())["event"])
    # plan_created, ret_1 started+finished, and gen_1 node_started MUST already be in queue
    assert seen == ["plan_created", "node_started", "node_finished", "node_started"]

    allow_gen_finish.set()
    await asyncio.wait_for(ver_entered.wait(), timeout=5.0)
    seen_mid: list[str] = []
    while not q.empty():
        seen_mid.append((await q.get())["event"])
    # gen_1 node_finished + ver_1 node_started MUST arrive BEFORE ver_1 finishes
    assert seen_mid == ["node_finished", "node_started"]

    allow_ver_finish.set()
    await asyncio.wait_for(task, timeout=5.0)
    seen_end: list[str] = []
    while not q.empty():
        seen_end.append((await q.get())["event"])
    assert seen_end == ["node_finished", "finished"]

    # Also verify run_static_rules emits plan_created -> gen -> verify in real time
    import neuroroute.baselines.static_rules as sr_mod

    gen_entered.clear()
    allow_gen_finish.clear()
    ver_entered.clear()
    allow_ver_finish.clear()
    monkeypatch.setattr(sr_mod, "run_verify", _gated_verify)
    q_sr: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)
    task_sr = asyncio.create_task(
        sr_mod.run_static_rules(
            QueryRequest(query="Provide medical dosage guidance", mode="static_rules"),
            cfg,
            reg,
            ret,
            event_queue=q_sr,
        )
    )
    await asyncio.wait_for(gen_entered.wait(), timeout=5.0)
    sr_start: list[str] = []
    while not q_sr.empty():
        sr_start.append((await q_sr.get())["event"])
    assert sr_start == ["plan_created", "node_started"]
    allow_gen_finish.set()
    await asyncio.wait_for(ver_entered.wait(), timeout=5.0)
    sr_mid: list[str] = []
    while not q_sr.empty():
        sr_mid.append((await q_sr.get())["event"])
    assert sr_mid == ["node_finished", "node_started"]
    allow_ver_finish.set()
    await asyncio.wait_for(task_sr, timeout=5.0)
    sr_end: list[str] = []
    while not q_sr.empty():
        sr_end.append((await q_sr.get())["event"])
    assert sr_end == ["node_finished", "finished"]


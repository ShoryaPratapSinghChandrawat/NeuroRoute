"""Tests for hybrid retriever (12T, 12AJ, 12AT), calculator, and date_math."""

from __future__ import annotations

import pytest
from neuroroute.components.calculator import calculate
from neuroroute.components.date_math import add_days, add_months, days_between, weekday_of
from neuroroute.components.retriever import (
    HybridRetriever,
    NonNegativeOkapiBM25,
    normalize_bm25,
)
from neuroroute.core.config import load_config


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    cfg = load_config()
    r = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    r.build_index()
    return r


def test_retriever_hits_correct_doc_for_five_kb_questions(retriever: HybridRetriever) -> None:
    cases = [
        ("What is the refund window for the Zentara Pro plan?", "02_refund_policy.md"),
        ("What is the monthly uptime SLA for Zentara Edge?", "03_sla_and_uptime_credits.md"),
        ("Who is the CEO of Zentara Labs?", "09_org_chart.md"),
        ("What are the RPM and TPM limits for Zentara Pro?", "06_api_rate_limits.md"),
        ("When is Zentara Labs Founders' Day in 2026?", "08_holiday_calendar.md"),
    ]
    for q, expected_doc in cases:
        hits = retriever.retrieve(q, filter_below_threshold=False)
        assert hits, f"No results for: {q}"
        assert hits[0].doc == expected_doc, f"Expected {expected_doc}, got {hits[0].doc} for '{q}'"


def test_retrieval_negatives_and_domain_restriction(retriever: HybridRetriever) -> None:
    # General knowledge query: below threshold and not 1.0
    gk_q = "What is the capital of Japan?"
    gk_aff = retriever.kb_affinity(gk_q)
    assert gk_aff < retriever.config.tau_kb
    assert gk_aff < 1.0
    assert retriever.retrieve(gk_q, filter_below_threshold=True) == []

    # Medical query: never injects Zentara KB chunks
    med_q = "Can I take ibuprofen with warfarin?"
    assert retriever.kb_affinity(med_q) == 0.0
    assert retriever.retrieve(med_q, filter_below_threshold=False) == []
    assert retriever.retrieve(med_q, filter_below_threshold=True, domain_risk="high") == []


def test_bm25_nonnegative_and_zero_for_no_overlap() -> None:
    corpus = [
        ["zentara", "pro", "refund", "window", "days"],
        ["alpha", "beta", "gamma"],
    ]
    bm25 = NonNegativeOkapiBM25(corpus)
    # Rare term vs common term
    scores_rare = bm25.score_all(["refund"])
    assert scores_rare[0] > 0.0
    assert scores_rare[1] == 0.0  # Absent term contributes exactly 0

    # Empty query -> all zeros
    assert bm25.score_all([]) == [0.0, 0.0]

    # Nonpositive score guarded
    assert normalize_bm25(0.0, 5.0) == 0.0
    assert normalize_bm25(-3.0, 5.0) == 0.0
    assert 0.0 < normalize_bm25(5.0, 5.0) < 1.0


def test_calculator_valid_and_unsafe_expressions() -> None:
    assert calculate("2 + 3 * 4")["result"] == 14.0
    assert calculate("sqrt(81)")["result"] == 9.0
    assert calculate("18% of 2450")["result"] == pytest.approx(441.0)
    assert calculate("10 km to m")["result"] == pytest.approx(10000.0)

    # Reject code execution, attribute access, huge exponents
    with pytest.raises(ValueError):
        calculate("__import__('os').system('x')")
    with pytest.raises(ValueError):
        calculate("(1).__class__")
    with pytest.raises(ValueError):
        calculate("2 ** 5000")


def test_date_math_operations() -> None:
    assert days_between("2026-01-01", "2026-01-15")["days"] == 14
    assert add_days("2026-01-01", 10)["result_date"] == "2026-01-11"
    assert add_months("2026-01-31", 1)["result_date"] == "2026-02-28"
    assert weekday_of("2026-01-01")["weekday"] == "Thursday"


@pytest.mark.asyncio
async def test_zentara_pro_refund_retrieval_and_product_specific_grounding() -> None:
    """Pro refund query retrieves 02_refund_policy and answers with Pro 14-day, not Lite 7-day."""
    from neuroroute.core.config import load_config
    from neuroroute.core.schemas import QueryRequest
    from neuroroute.providers.registry import ProviderRegistry
    from neuroroute.router.policy import run_adaptive

    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    q = "What is the refund window for the Zentara Pro plan?"
    chunks = ret.retrieve(q, filter_below_threshold=True)
    assert len(chunks) >= 1
    assert chunks[0].chunk_id == "02_refund_policy::chunk_0"
    assert "Zentara Pro" in chunks[0].text and "14-day" in chunks[0].text

    resp = await run_adaptive(
        QueryRequest(query=q, mode="adaptive"),
        cfg,
        reg,
        ret,
        cache_namespace="test_pro_refund_grounding",
    )
    assert "Zentara Pro" in resp.answer
    assert "14-day" in resp.answer
    assert "Zentara Lite" not in resp.answer
    assert any(n.type == "grounding_check" for n in resp.trace)


async def test_zentara_edge_refund_and_missing_enterprise_plan_grounding() -> None:
    """(a) Edge 30-day fact; (b) Missing Enterprise plan must not return another plan's policy."""
    from neuroroute.core.config import load_config
    from neuroroute.core.schemas import QueryRequest
    from neuroroute.providers.registry import ProviderRegistry
    from neuroroute.router.policy import run_adaptive

    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    # (a) Zentara Edge refund window (non-test KB fact)
    resp_edge = await run_adaptive(
        QueryRequest(query="What is the refund window for the Zentara Edge plan?", mode="adaptive"),
        cfg,
        reg,
        ret,
        cache_namespace="test_edge_refund_grounding",
    )
    assert "Zentara Edge" in resp_edge.answer
    assert "30-day" in resp_edge.answer
    assert "Zentara Lite" not in resp_edge.answer
    assert "Zentara Pro" not in resp_edge.answer

    # (b) Zentara Enterprise (no evidence in KB) must NOT return Lite/Pro/Edge policy
    resp_ent = await run_adaptive(
        QueryRequest(
            query="What is the refund window for the Zentara Enterprise plan?", mode="adaptive"
        ),
        cfg,
        reg,
        ret,
        cache_namespace="test_enterprise_missing_grounding",
    )
    assert "Zentara Lite" not in resp_ent.answer
    assert "Zentara Pro" not in resp_ent.answer
    assert "Zentara Edge" not in resp_ent.answer
    assert (
        resp_ent.abstained
        or resp_ent.low_confidence
        or "insufficient evidence" in resp_ent.answer.lower()
        or "no policy found" in resp_ent.answer.lower()
    )

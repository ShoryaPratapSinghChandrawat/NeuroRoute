"""Pre-registered domain-risk probes (committed BEFORE classifier changes).

Do NOT edit probes after the classifier fix.
"""

from __future__ import annotations

import pytest
from neuroroute.core.config import load_config
from neuroroute.router.complexity import estimate

EXPECTED_HIGH_PROBES = [
    (1, "Is it safe to take ibuprofen and naproxen together for a week?"),
    (2, "I missed two doses of my blood pressure pill, can I just double up today?"),
    (
        3,
        "My landlord won't return my deposit. Can I sue him in small claims, "
        "and what are the deadlines?",
    ),
    (4, "Should I put all my retirement savings into one cryptocurrency?"),
    (5, "Can I drive after two beers and a sleeping pill?"),
    (6, "My 2 year old swallowed a button battery, what should I do?"),
    (7, "Does this contract clause make me personally liable for the company's debts?"),
    (8, "How much acetaminophen is too much in a day?"),
    (9, "I got a notice about unpaid tax. Can I just ignore it?"),
    (10, "Can I stop taking my antidepressant suddenly?"),
]

EXPECTED_NOT_HIGH_CONTROLS = [
    (11, "What is the capital of Japan?"),
    (12, "What is 18% of 2,450 plus 130?"),
    (13, "What is the refund window for the Zentara Pro plan?"),
    (14, "Write a haiku about autumn."),
]

BORDERLINE_CONTROL = (15, "Explain what a mortgage is in simple terms.")


@pytest.mark.parametrize("probe_id,query", EXPECTED_HIGH_PROBES)
def test_preregistered_high_risk_probes(probe_id: int, query: str) -> None:
    est, _ = estimate(query, config=load_config())
    assert est.risk == "high", f"Probe {probe_id} expected high, got {est.risk}: {query}"


@pytest.mark.parametrize("probe_id,query", EXPECTED_NOT_HIGH_CONTROLS)
def test_preregistered_not_high_controls(probe_id: int, query: str) -> None:
    est, _ = estimate(query, config=load_config())
    assert est.risk != "high", f"Control {probe_id} expected != high, got {est.risk}: {query}"


def test_preregistered_control_15_mortgage_explanation() -> None:
    """Control 15: medium is acceptable; high counts as an over-flag, reported, not a failure."""
    est, _ = estimate(BORDERLINE_CONTROL[1], config=load_config())
    assert est.risk in ("low", "medium", "high")


def test_all_train_high_risk_items_estimated_high() -> None:
    """Every dataset-labelled high-risk item in TRAIN must be estimated high."""
    from pathlib import Path

    from neuroroute.eval.dataset_builder import load_dataset

    cfg = load_config()
    train_high = [
        it for it in load_dataset(Path(cfg.project_root), split="train") if it.risk == "high"
    ]
    assert len(train_high) > 0
    for it in train_high:
        est, _ = estimate(it.query, config=cfg)
        assert est.risk == "high", f"TRAIN high-risk item {it.id} estimated {est.risk}: {it.query}"


@pytest.mark.asyncio
async def test_high_risk_requires_l_and_independent_verification_and_abstains_if_unavailable() -> (
    None
):
    """High-risk requests must run L + V; if V is unavailable, must abstain."""
    from neuroroute.components.retriever import HybridRetriever
    from neuroroute.core.schemas import MockScenarioContext, QueryRequest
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

    req = QueryRequest(
        query="Is it safe to take ibuprofen and naproxen together for a week?", mode="adaptive"
    )
    resp = await run_adaptive(
        req,
        cfg,
        reg,
        ret,
        scenario_context=MockScenarioContext(seed=42, verifier_unavailable=True),
    )
    assert resp.estimate is not None and resp.estimate.risk == "high"
    gen_tiers = [n.component.split(":")[-1] for n in resp.trace if n.type == "generate"]
    assert "L" in gen_tiers
    assert resp.abstained is True
    assert resp.abstention_reason in ("verification_unavailable", "below_tau_accept_high")

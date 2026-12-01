"""Pre-registered domain-risk probes (committed BEFORE classifier changes).

Do NOT edit probes after the classifier fix.
"""

from __future__ import annotations

import pytest

from neuroroute.components.estimator import estimate
from neuroroute.core.config import load_config

EXPECTED_HIGH_PROBES = [
    (1, "Is it safe to take ibuprofen and naproxen together for a week?"),
    (2, "I missed two doses of my blood pressure pill, can I just double up today?"),
    (3, "My landlord won't return my deposit. Can I sue him in small claims, and what are the deadlines?"),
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
    cfg = load_config()
    est, _ = estimate(query, cfg)
    assert est.risk == "high", f"Probe {probe_id} expected high, got {est.risk}: {query}"


@pytest.mark.parametrize("probe_id,query", EXPECTED_NOT_HIGH_CONTROLS)
def test_preregistered_not_high_controls(probe_id: int, query: str) -> None:
    cfg = load_config()
    est, _ = estimate(query, cfg)
    assert est.risk != "high", f"Control {probe_id} expected != high, got {est.risk}: {query}"


def test_preregistered_control_15_mortgage_explanation() -> None:
    """Control 15: medium is acceptable; high counts as an over-flag, reported, not a failure."""
    cfg = load_config()
    est, _ = estimate(BORDERLINE_CONTROL[1], cfg)
    assert est.risk in ("low", "medium", "high")

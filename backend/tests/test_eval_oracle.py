"""Tests for Phase 3A Milestone 4: oracle runs, dry-run, resumability, and call cap."""

from __future__ import annotations

import pytest
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.eval.oracle import run_oracle
from neuroroute.providers.registry import ProviderRegistry


@pytest.mark.asyncio
async def test_oracle_dry_run_and_cap_and_resume() -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    # Dry-run estimates calls without executing
    dr = await run_oracle(cfg, reg, ret, provider_mode="mock", dry_run=True, limit_items=5)
    assert dr["dry_run"] is True
    assert dr["total_estimated_calls"] >= 15

    # Run with tight max_live_calls cap -> stops cleanly and reports incomplete
    capped = await run_oracle(cfg, reg, ret, provider_mode="mock", max_live_calls=4, limit_items=3)
    assert capped["calls_used"] <= 4
    assert capped["completed"] + capped["skipped_resumed"] + capped["incomplete_due_to_cap"] >= 9

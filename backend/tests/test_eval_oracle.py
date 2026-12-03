"""Tests for Phase 3A Milestone 4: oracle isolation, dry-run, resume, cap, & tuner isolation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ArtifactPolicy, MockScenarioContext, QueryRequest
from neuroroute.eval.oracle import run_oracle
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive


@pytest.mark.asyncio
async def test_oracle_dry_run_and_cap_and_resume(tmp_path: Path) -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    iso_oracle = tmp_path / "oracle_runs.mock.jsonl"

    # Dry-run estimates calls without executing
    dr = await run_oracle(
        cfg,
        reg,
        ret,
        provider_mode="mock",
        dry_run=True,
        limit_items=5,
        out_path_override=iso_oracle,
    )
    assert dr["dry_run"] is True
    assert dr["total_estimated_calls"] >= 15

    # Run with tight max_live_calls cap -> stops cleanly and reports incomplete
    capped = await run_oracle(
        cfg,
        reg,
        ret,
        provider_mode="mock",
        max_live_calls=4,
        limit_items=3,
        out_path_override=iso_oracle,
    )
    assert capped["calls_used"] <= 4
    assert capped["completed"] + capped["skipped_resumed"] + capped["incomplete_due_to_cap"] >= 9

    # Resume with higher cap -> skips already-completed records with zero duplicates
    resumed = await run_oracle(
        cfg,
        reg,
        ret,
        provider_mode="mock",
        max_live_calls=20,
        limit_items=3,
        out_path_override=iso_oracle,
    )
    assert resumed["skipped_resumed"] == capped["completed"]
    lines = [ln for ln in iso_oracle.read_text(encoding="utf-8").splitlines() if ln.strip()]
    import json

    rec_ids = [json.loads(ln)["record_id"] for ln in lines]
    assert len(rec_ids) == len(set(rec_ids)), "Duplicate record_ids found after resume"


@pytest.mark.asyncio
async def test_tuner_candidate_isolation_from_disk_artifacts() -> None:
    """Candidate evaluation must ignore any policy.tuned.yaml on disk and use injected policy."""
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    dummy_tuned = cfg.project_root / "config" / "policy.tuned.yaml"
    assert not dummy_tuned.exists()
    try:
        # Place a dummy tuned artifact on disk with extreme thresholds
        dummy_tuned.write_text(
            yaml.safe_dump(
                {
                    "tau_route": {"low": 0.99, "medium": 0.99, "high": 0.99},
                    "tau_accept": {"low": 0.99, "medium": 0.99, "high": 0.99},
                    "epsilon": 0.42,
                }
            ),
            encoding="utf-8",
        )

        # Injected loose candidate (S-tier start) vs strict candidate (L-tier start)
        loose_cfg = cfg.model_copy(deep=True)
        loose_cfg.policy.tau_route = {"low": 0.50, "medium": 0.70, "high": 0.85}
        loose_cfg.policy.epsilon = 0.02

        strict_cfg = cfg.model_copy(deep=True)
        strict_cfg.policy.tau_route = {"low": 0.95, "medium": 0.95, "high": 0.96}
        strict_cfg.policy.epsilon = 0.07

        req = QueryRequest(query="What is the capital of Japan?", mode="adaptive")
        scen = MockScenarioContext(seed=42, gold_answer="Tokyo", difficulty=0.2)

        resp_loose = await run_adaptive(
            req,
            loose_cfg,
            reg,
            ret,
            internal_mode="adaptive",
            artifact_policy=ArtifactPolicy.NEVER,
            scenario_context=scen,
            cache_namespace="test_tuner_iso_loose",
        )
        resp_strict = await run_adaptive(
            req,
            strict_cfg,
            reg,
            ret,
            internal_mode="adaptive",
            artifact_policy=ArtifactPolicy.NEVER,
            scenario_context=scen,
            cache_namespace="test_tuner_iso_strict",
        )

        st_loose = next(n.params["tier"] for n in resp_loose.plan.nodes if n.type == "generate")
        st_strict = next(n.params["tier"] for n in resp_strict.plan.nodes if n.type == "generate")
        assert st_loose == "S"
        assert st_strict in ("M", "L")
        assert st_loose != st_strict
        assert resp_loose.plan.stop_policy.epsilon == 0.02
        assert resp_strict.plan.stop_policy.epsilon == 0.07
        assert resp_loose.plan.stop_policy.epsilon != 0.42
    finally:
        if dummy_tuned.exists():
            dummy_tuned.unlink()


@pytest.mark.asyncio
async def test_live_mode_evaluation_never_falls_back_to_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict LIVE evaluation (12H) must fail rather than silently falling back to MockProvider."""
    from neuroroute.core.schemas import NeuroRouteError
    from neuroroute.eval.dataset_builder import load_dataset
    from neuroroute.eval.run_eval import run_mode_evaluation

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    base_cfg = load_config()
    (tmp_path / "config" / "prompts").mkdir(parents=True, exist_ok=True)
    for fn in ("models.yaml", "policy.yaml", "retrieval.yaml"):
        (tmp_path / "config" / fn).write_text(
            (base_cfg.project_root / "config" / fn).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    for pf in (base_cfg.project_root / "config" / "prompts").glob("*.yaml"):
        (tmp_path / "config" / "prompts" / pf.name).write_text(
            pf.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)

    cfg = load_config(project_root=tmp_path)
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        base_cfg.project_root / "backend" / "data" / "kb_docs",
        base_cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()
    val_one = load_dataset(base_cfg.project_root, split="val")[:1]

    with pytest.raises(NeuroRouteError):
        await run_mode_evaluation(
            "fixed_small",
            val_one,
            cfg,
            reg,
            ret,
            provider_mode="live",
            split="val",
        )

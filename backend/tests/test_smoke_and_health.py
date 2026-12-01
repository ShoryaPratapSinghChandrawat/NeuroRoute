"""Mocked tests for extended smoke command and health --models account-list reporting."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from neuroroute.cli import main as cli_main
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.eval.smoke import build_smoke_plan, run_smoke_test
from neuroroute.providers.registry import ProviderRegistry


def test_smoke_dry_run_plan_covers_all_required_checks(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["smoke", "--dry-run", "--max-live-calls", "12"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["max_live_calls"] == 12
    assert len(out["planned_queries"]) == 5
    queries_text = " ".join(q["query"] for q in out["planned_queries"]).lower()
    assert "zentara enterprise" in queries_text
    assert "ibuprofen" in queries_text and "warfarin" in queries_text
    checks_text = " ".join(out["checks"]).lower()
    assert "reasoning" in checks_text
    assert "family" in checks_text


@pytest.mark.asyncio
async def test_smoke_fails_before_generation_when_model_not_in_account_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq-key-never-printed")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key-never-printed")

    cfg = load_config()
    reg = ProviderRegistry(cfg)
    # Mock provider list_models returning ONLY new candidates (none of the configured IDs)
    reg.providers["groq"].list_models = AsyncMock(
        return_value=["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
    )
    reg.providers["gemini"].list_models = AsyncMock(return_value=["gemini-3.8-flash"])
    reg.providers["groq"].generate = AsyncMock(side_effect=AssertionError("Must not generate!"))
    reg.providers["gemini"].generate = AsyncMock(side_effect=AssertionError("Must not generate!"))

    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    res = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=10)
    assert res["status"] == "FAILED_MODEL_AVAILABILITY"
    assert len(res["missing_models"]) >= 1
    serialized = json.dumps(res)
    assert "dummy-groq-key-never-printed" not in serialized
    assert "dummy-gemini-key-never-printed" not in serialized


@pytest.mark.asyncio
async def test_health_models_marks_available_and_not_in_account_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-secret")

    cfg = load_config()
    reg = ProviderRegistry(cfg)
    reg.providers["groq"].list_models = AsyncMock(
        return_value=["llama-3.1-8b-instant", "openai/gpt-oss-20b"]
    )
    reg.providers["gemini"].list_models = AsyncMock(return_value=["gemini-3.8-flash"])

    info = await reg.health_models(query_live=True)
    by_tier = {m["tier"]: m for m in info["models"]}
    assert by_tier["S"]["account_status"] == "AVAILABLE"
    assert by_tier["M"]["account_status"] == "NOT IN ACCOUNT LIST"
    assert by_tier["V"]["account_status"] == "NOT IN ACCOUNT LIST"
    assert info["account_models"]["groq"] == ["llama-3.1-8b-instant", "openai/gpt-oss-20b"]
    assert info["account_models"]["gemini"] == ["gemini-3.8-flash"]
    serialized = json.dumps(info)
    assert "dummy-groq-secret" not in serialized
    assert "dummy-gemini-secret" not in serialized
    assert build_smoke_plan(cfg)["dry_run"] is True


@pytest.mark.asyncio
async def test_health_models_verifier_eligibility_distinguishes_checks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NR-CODEX-007: independent_verifier_available reflects real live readiness, not just keys."""
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")

    # 1. Mock mode separates mock_verifier_available from live_independent_verifier_available
    cfg_mock = load_config()
    cfg_mock.provider_mode = "mock"
    info_mock = await ProviderRegistry(cfg_mock).health_models(query_live=False)
    assert info_mock["verifier_status"]["mock_verifier_available"] is True
    assert info_mock["verifier_status"]["live_independent_verifier_available"] is False

    # 2. Live/auto mode with query_live=False must report unverified & unavailable
    cfg = load_config()
    cfg.provider_mode = "auto"
    reg = ProviderRegistry(cfg)
    info_unverified = await reg.health_models(query_live=False)
    vs_u = info_unverified["verifier_status"]
    assert vs_u["credential_configured"] is True
    assert vs_u["model_accessible"] is None
    assert vs_u["model_accessibility_status"] == "unverified"
    assert info_unverified["independent_verifier_available"] is False

    # Setup accessible mock lists for L (groq) and V (gemini)
    l_id = cfg.models.tiers["L"].model_id
    v_id = cfg.models.tiers["V"].model_id
    reg.providers["groq"].list_models = AsyncMock(return_value=[l_id])
    reg.providers["gemini"].list_models = AsyncMock(return_value=[v_id])

    # 3. query_live=True with billing=unknown -> still NOT available
    info_unk = await reg.health_models(query_live=True)
    assert info_unk["verifier_status"]["model_accessible"] is True
    assert info_unk["verifier_status"]["billing_verified"] is False
    assert info_unk["verifier_status"]["billing_policy_eligible"] is False
    assert info_unk["independent_verifier_available"] is False

    # 4. billing=paid with allow_paid_providers=False -> verified billing, ineligible by policy
    cfg.models.tiers["L"].billing = "free"
    cfg.models.tiers["V"].billing = "paid"
    info_paid_blocked = await reg.health_models(query_live=True)
    assert info_paid_blocked["verifier_status"]["billing_verified"] is True
    assert info_paid_blocked["verifier_status"]["billing_policy_eligible"] is False
    assert info_paid_blocked["independent_verifier_available"] is False

    # 5. allow_paid_providers=True + USD bounds + cap > 0 -> becomes available
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 1.0
    cfg.models.tiers["V"].usd_per_1k_in = 0.01
    cfg.models.tiers["V"].usd_per_1k_out = 0.02
    info_paid_ok = await reg.health_models(query_live=True)
    assert info_paid_ok["verifier_status"]["billing_policy_eligible"] is True
    assert info_paid_ok["verifier_status"]["live_independent_verifier_available"] is True
    assert info_paid_ok["independent_verifier_available"] is True

    # 6. Same family on L and V -> families_independent=False -> unavailable
    orig_v_fam = cfg.models.tiers["V"].family
    cfg.models.tiers["V"].family = cfg.models.tiers["L"].family
    info_same_fam = await reg.health_models(query_live=True)
    assert info_same_fam["verifier_status"]["families_independent"] is False
    assert info_same_fam["independent_verifier_available"] is False
    cfg.models.tiers["V"].family = orig_v_fam

    # 7. Verifier absent from live account list -> model_accessible=False -> unavailable
    cfg.models.tiers["V"].billing = "free"
    reg.providers["gemini"].list_models = AsyncMock(return_value=[])
    info_no_acc = await reg.health_models(query_live=True)
    assert info_no_acc["verifier_status"]["model_accessible"] is False
    assert info_no_acc["independent_verifier_available"] is False

    # 8. Separate sync test checks CLI health output without nested asyncio.run()


def test_health_cli_prints_verifier_breakdown(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    capsys.readouterr()
    assert cli_main(["health"]) == 0
    out_cli = capsys.readouterr().out
    assert "live=False" in out_cli
    assert "access=unverified" in out_cli

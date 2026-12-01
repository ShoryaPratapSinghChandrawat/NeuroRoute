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

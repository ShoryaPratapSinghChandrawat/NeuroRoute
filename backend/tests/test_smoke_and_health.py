"""Mocked tests for extended smoke command and health --models account-list reporting."""

from __future__ import annotations

import json
from pathlib import Path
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
    tmp_path: Path,
) -> None:
    """F7: independent_verifier_available requires probe TTL, verified billing, & real families."""
    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import (
        BillingVerificationEvidence,
        GenerationCapabilityEvidence,
        issue_signed_capability_attestation,
    )
    from neuroroute.providers.cache import ResponseCache

    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    cap_secret = b"synthetic-health-cap-secret"

    # 1. Mock mode exposes simulated_verifier_available separately & keeps live False
    cfg_mock = load_config()
    cfg_mock.provider_mode = "mock"
    info_mock = await ProviderRegistry(
        cfg_mock, cache=ResponseCache(tmp_path / "m.db", enabled=False)
    ).health_models(query_live=False)
    assert info_mock["simulated_verifier_available"] is True
    assert info_mock["verifier_status"]["mock_simulated_verifier"] is True
    assert info_mock["independent_verifier_available"] is False
    assert info_mock["verifier_status"]["live_independent_verifier_available"] is False

    # 2. Live/auto mode with query_live=False has no probe -> unavailable
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "h_spend.db")
    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "l1.db", enabled=False),
        capability_trust_roots={"test-cap-k1": cap_secret},
    )
    info_unverified = await reg.health_models(query_live=False)
    vs_u = info_unverified["verifier_status"]
    assert vs_u["configured"] is True
    assert vs_u["credential_configured"] is True
    assert vs_u["model_list_probe_success"] is False
    assert vs_u["generation_capability_verified"] is False
    assert vs_u["generation_capability_status"] == "unverified"
    assert vs_u["operational_probe_success"] is False
    assert vs_u["operational_probe_timestamp"] is None
    assert vs_u["account_model_list_accessible"] is None
    assert vs_u["model_accessibility_status"] == "unverified"
    assert info_unverified["independent_verifier_available"] is False

    # Setup accessible mock lists for L (groq) and V (gemini)
    l_id = cfg.models.tiers["L"].model_id
    v_id = cfg.models.tiers["V"].model_id
    reg.providers["groq"].list_models = AsyncMock(return_value=[l_id])
    reg.providers["gemini"].list_models = AsyncMock(return_value=[v_id])

    # 3. Raw YAML billing='free' + list_models ONLY -> list accessible, NOT operational!
    cfg.models.tiers["L"].billing = "free"
    cfg.models.tiers["V"].billing = "free"
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    info_yaml_free = await reg.health_models(query_live=True, probe_ttl_s=60.0, now=t0)
    vs_yf = info_yaml_free["verifier_status"]
    assert vs_yf["account_model_list_accessible"] is True
    assert vs_yf["model_list_probe_success"] is True
    assert vs_yf["generation_capability_verified"] is False
    assert vs_yf["generation_capability_status"] == "unverified"
    assert vs_yf["operational_probe_success"] is False
    assert vs_yf["operational_probe_timestamp"] is not None
    assert vs_yf["operational_probe_expiry"] is not None
    assert vs_yf["billing_status_configured"] == {"L": "free", "V": "free"}
    assert vs_yf["billing_verified"] is False
    assert vs_yf["billing_eligibility_independently_verified"] is False
    assert info_yaml_free["independent_verifier_available"] is False

    # 4a. Billing verified + list_models ONLY (NO generation capability) MUST stay False!
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider=cfg.models.tiers["L"].provider,
            model_id=l_id,
            verified_billing="free",
            source="groq_account_probe",
            verified_at=t0,
            expires_at=t0 + timedelta(hours=1),
        )
    )
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider=cfg.models.tiers["V"].provider,
            model_id=v_id,
            verified_billing="free",
            source="gemini_billing_audit",
            verified_at=t0,
            expires_at=t0 + timedelta(hours=1),
        )
    )
    info_list_only = await reg.health_models(query_live=True, probe_ttl_s=60.0, now=t0)
    assert info_list_only["verifier_status"]["account_model_list_accessible"] is True
    # Finding B: unsigned BillingVerificationEvidence is NOT independently provider-verified
    assert info_list_only["verifier_status"]["billing_eligibility_independently_verified"] is False
    assert info_list_only["verifier_status"]["generation_capability_verified"] is False
    assert info_list_only["verifier_status"]["operational_available"] is False
    assert info_list_only["independent_verifier_available"] is False

    # Unsigned GenerationCapabilityEvidence (including allowlisted source) MUST be rejected
    with pytest.raises(ValueError, match="Unsigned GenerationCapabilityEvidence"):
        reg.record_generation_capability(
            GenerationCapabilityEvidence(
                provider=cfg.models.tiers["L"].provider,
                model_id=l_id,
                capable=True,
                status="verified",
                source="safe_generation_probe",
                verified_at=t0,
                expires_at=t0 + timedelta(hours=1),
            )
        )

    # 4b. Add fresh signed capability attestations for L and V -> becomes operational
    reg.record_generation_capability_attestation(
        issue_signed_capability_attestation(
            attestation_id="cap-l-1",
            key_id="test-cap-k1",
            secret_key=cap_secret,
            provider=cfg.models.tiers["L"].provider,
            model_id=l_id,
            capable=True,
            status="verified",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256="1" * 64,
            probe_response_digest_sha256="2" * 64,
            verified_at=t0,
            expires_at=t0 + timedelta(minutes=2),
        ),
        now=t0,
    )
    reg.record_generation_capability_attestation(
        issue_signed_capability_attestation(
            attestation_id="cap-v-1",
            key_id="test-cap-k1",
            secret_key=cap_secret,
            provider=cfg.models.tiers["V"].provider,
            model_id=v_id,
            capable=True,
            status="verified",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256="3" * 64,
            probe_response_digest_sha256="4" * 64,
            verified_at=t0,
            expires_at=t0 + timedelta(minutes=2),
        ),
        now=t0,
    )
    info_ok = await reg.health_models(query_live=True, probe_ttl_s=60.0, now=t0)
    # Finding B: unsigned BillingVerificationEvidence is NOT independently provider-verified
    assert info_ok["verifier_status"]["billing_eligibility_independently_verified"] is False
    assert info_ok["verifier_status"]["generation_capability_verified"] is True
    assert info_ok["verifier_status"]["generation_capability_status"] == "verified"
    assert info_ok["verifier_status"]["generator_verifier_families_independent"] is True
    assert info_ok["verifier_status"]["operational_available"] is True
    assert info_ok["independent_verifier_available"] is True

    # 5. Cached probe within TTL stays valid; once TTL expires, reports expired & unavailable
    info_cached_ok = await reg.health_models(query_live=False, now=t0 + timedelta(seconds=30))
    assert info_cached_ok["verifier_status"]["operational_probe_expired"] is False
    assert info_cached_ok["independent_verifier_available"] is True

    info_expired = await reg.health_models(query_live=False, now=t0 + timedelta(seconds=61))
    assert info_expired["verifier_status"]["operational_probe_expired"] is True
    assert info_expired["verifier_status"]["operational_probe_success"] is False
    assert info_expired["verifier_status"]["model_accessible"] is None
    assert info_expired["independent_verifier_available"] is False

    # 6. Probe failure marks unavailable even when keys/billing/capability exist
    reg.providers["gemini"].list_models = AsyncMock(side_effect=RuntimeError("probe failed"))
    info_probe_fail = await reg.health_models(query_live=True, now=t0)
    assert info_probe_fail["verifier_status"]["operational_probe_success"] is False
    assert info_probe_fail["independent_verifier_available"] is False
    reg.providers["gemini"].list_models = AsyncMock(return_value=[v_id])

    # 7. Fake distinct YAML family labels cannot mask identical underlying model families
    orig_v_model = cfg.models.tiers["V"].model_id
    orig_v_fam = cfg.models.tiers["V"].family
    cfg.models.tiers["V"].model_id = "meta-llama/llama-3.3-70b-instruct"
    cfg.models.tiers["V"].family = "completely-fake-different-label"
    reg.providers["gemini"].list_models = AsyncMock(
        return_value=["meta-llama/llama-3.3-70b-instruct"]
    )
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider=cfg.models.tiers["V"].provider,
            model_id=cfg.models.tiers["V"].model_id,
            verified_billing="free",
            source="gemini_billing_audit",
            verified_at=t0,
            expires_at=t0 + timedelta(hours=1),
        )
    )
    reg.record_generation_capability_attestation(
        issue_signed_capability_attestation(
            attestation_id="cap-v-fake-fam",
            key_id="test-cap-k1",
            secret_key=cap_secret,
            provider=cfg.models.tiers["V"].provider,
            model_id=cfg.models.tiers["V"].model_id,
            capable=True,
            status="verified",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256="5" * 64,
            probe_response_digest_sha256="6" * 64,
            verified_at=t0,
            expires_at=t0 + timedelta(minutes=10),
        ),
        now=t0,
    )
    info_fake_label = await reg.health_models(query_live=True, now=t0)
    assert info_fake_label["verifier_status"]["generator_verifier_families_independent"] is False
    assert info_fake_label["independent_verifier_available"] is False
    cfg.models.tiers["V"].model_id = orig_v_model
    cfg.models.tiers["V"].family = orig_v_fam
    reg.providers["gemini"].list_models = AsyncMock(return_value=[v_id])

    # 8. Fallback family collision also marks generator/verifier families non-independent
    orig_fb = list(cfg.models.tiers["L"].fallback_chain)
    cfg.models.tiers["L"].fallback_chain = ["V"]
    info_fb_collide = await reg.health_models(query_live=True, now=t0)
    assert info_fb_collide["verifier_status"]["generator_verifier_families_independent"] is False
    assert info_fb_collide["independent_verifier_available"] is False
    cfg.models.tiers["L"].fallback_chain = orig_fb

    # 9. Denied / unsupported generation capability flips status & blocks readiness
    reg.record_generation_capability_attestation(
        issue_signed_capability_attestation(
            attestation_id="cap-v-denied",
            key_id="test-cap-k1",
            secret_key=cap_secret,
            provider=cfg.models.tiers["V"].provider,
            model_id=v_id,
            capable=False,
            status="denied_or_unsupported",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256="7" * 64,
            probe_response_digest_sha256="8" * 64,
            verified_at=t0,
            expires_at=t0 + timedelta(minutes=2),
            reason="quota_or_permission_denied",
        ),
        now=t0,
    )
    info_denied = await reg.health_models(query_live=True, now=t0)
    assert info_denied["verifier_status"]["account_model_list_accessible"] is True
    assert info_denied["verifier_status"]["generation_capability_verified"] is False
    assert info_denied["verifier_status"]["generation_capability_status"] == "denied_or_unsupported"
    assert info_denied["independent_verifier_available"] is False

    # 10. Missing credential marks unavailable
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    info_nokey = await reg.health_models(query_live=True, now=t0)
    assert info_nokey["verifier_status"]["credential_configured"] is False
    assert info_nokey["independent_verifier_available"] is False


def test_health_cli_prints_verifier_breakdown(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    capsys.readouterr()
    assert cli_main(["health"]) == 0
    out_cli = capsys.readouterr().out
    assert "live=False" in out_cli
    assert "gen_cap=unverified" in out_cli
    assert "access=unverified" in out_cli
    assert "simulated=True" in out_cli

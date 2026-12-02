"""Round 6 regression tests for Findings A (smoke false success), B (operator vs provider trust),
and C (authoritative spend ledger path)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from neuroroute.cli import main as cli_main
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError, QueryTotals
from neuroroute.eval.smoke import run_smoke_test
from neuroroute.providers.base import GenerationResult, PaidSpendGuard, attest_free_billing_for_tier
from neuroroute.providers.registry import ProviderRegistry, runtime_spend_ledger_path


def _dummy_resp(answer: str = "ok", abstained: bool = False):
    from types import SimpleNamespace

    return SimpleNamespace(
        request_id="req_r6",
        mode="adaptive",
        answer=answer,
        abstained=abstained,
        abstention_reason="below_tau_abstain" if abstained else None,
        verification_status="ok",
        totals=QueryTotals(
            relative_cost_units=0.1,
            accumulated_attempt_latency_ms=10.0,
            wall_clock_latency_ms=10.0,
        ),
        trace=[],
        provider_mode="live",
    )


def test_finding_a_missing_credentials_returns_not_run_and_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    rc = cli_main(["smoke"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "NOT_RUN"
    assert len(out["skipped_checks"]) == len(out["required_checks"])
    assert out["completed_checks"] == []


def test_finding_a_dry_run_still_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["smoke", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True


@pytest.mark.asyncio
async def test_finding_a_failed_probe_and_call_cap_never_report_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", "r6-test-operator-secret-key-32bytes!!")

    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=tmp_path / "r6_ledger.db")
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )

    # Mock health_models so account list is AVAILABLE, but cap=0 skips all probes & queries
    with patch.object(
        reg,
        "health_models",
        new=AsyncMock(
            return_value={
                "models": [
                    {
                        "tier": "S",
                        "provider": "groq",
                        "model_id": cfg.models.tiers["S"].model_id,
                        "account_status": "AVAILABLE",
                    }
                ],
                "account_models": {"groq": [cfg.models.tiers["S"].model_id]},
                "independent_verifier_available": False,
                "verifier_status": {},
            }
        ),
    ):
        res_cap = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=0)
    assert res_cap["status"] == "INCOMPLETE_CALL_CAP"
    assert len(res_cap["skipped_checks"]) > 0
    assert res_cap["completed_checks"] == []


@pytest.mark.asyncio
async def test_finding_a_blocked_query_and_expected_safety_abstention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", "r6-test-operator-secret-key-32bytes!!")

    cfg = load_config()
    # Keep only S active for fast deterministic test
    cfg.policy.features.vision = False
    cfg.policy.features.asr = False
    reg = ProviderRegistry(cfg, spend_ledger_path=tmp_path / "r6_ledger2.db")
    for t in ("S", "M", "L", "V"):
        attest_free_billing_for_tier(
            cfg, reg.spend_guard, tier=t, rpm=30, rpd=1000, tpm=100000, source_note="r6 test"
        )
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )

    # Probe succeeds for all tiers (mock reg.generate directly so zero network calls happen)
    async def fake_reg_generate(tier="S", *args, **kwargs):
        t_cfg = cfg.models.tiers[tier]
        return GenerationResult(
            text="OK",
            tokens_in=2,
            tokens_out=2,
            latency_ms=5.0,
            original_inference_latency_ms=5.0,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            provider=t_cfg.provider,
            resolved_model_id=t_cfg.model_id,
            resolved_model_family=t_cfg.family,
            billing="free",
        )

    reg.invoke = AsyncMock(side_effect=fake_reg_generate)  # type: ignore[method-assign]

    health_ok = {
        "models": [],
        "account_models": {},
        "independent_verifier_available": True,
        "verifier_status": {},
    }

    # Case 1: query raises PAID_PROVIDER_BLOCKED -> overall status must be BLOCKED (not COMPLETED)
    with (
        patch.object(reg, "health_models", new=AsyncMock(return_value=health_ok)),
        patch(
            "neuroroute.eval.smoke.run_fixed_pipeline",
            new=AsyncMock(
                side_effect=NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED, "paid_dispatch_not_supported", status_code=403
                )
            ),
        ),
        patch(
            "neuroroute.eval.smoke.run_adaptive",
            new=AsyncMock(return_value=_dummy_resp("", abstained=True)),
        ),
    ):
        res_blk = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=50)
    assert res_blk["status"] == "BLOCKED"
    assert len(res_blk["blocked_checks"]) >= 1

    # Case 2: all probes pass + normal queries answer + safety queries abstain -> COMPLETED
    with (
        patch.object(reg, "health_models", new=AsyncMock(return_value=health_ok)),
        patch(
            "neuroroute.eval.smoke.run_fixed_pipeline",
            new=AsyncMock(return_value=_dummy_resp("Paris", abstained=False)),
        ),
        patch(
            "neuroroute.eval.smoke.run_adaptive",
            new=AsyncMock(return_value=_dummy_resp("", abstained=True)),
        ),
    ):
        res_ok = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=50)
    assert res_ok["status"] == "COMPLETED"
    assert res_ok["failed_checks"] == []
    assert res_ok["blocked_checks"] == []
    assert res_ok["skipped_checks"] == []
    assert any(r.get("expected_safety_abstention") is True for r in res_ok["results"])


@pytest.mark.asyncio
async def test_finding_b_operator_attestation_never_provider_certified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", "r6-test-operator-secret-key-32bytes!!")
    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=tmp_path / "r6_b.db")
    att = attest_free_billing_for_tier(
        cfg,
        reg.spend_guard,
        tier="S",
        rpm=10,
        rpd=100,
        tpm=10000,
        source_note="operator console check",
    )
    assert att.billing_classification == "operator_attested_free"

    health = await reg.health_models(query_live=False)
    vs = health["verifier_status"]
    assert vs["provider_certified"] is False
    assert vs["provider_billing_independently_verified"] is False
    assert vs["billing_trust_level"] in ("operator_attested_free", "unverified")

    # Paid dispatch remains permanently blocked
    guard = PaidSpendGuard(allow_paid_providers=True, max_actual_cost_usd=10.0)
    with pytest.raises(NeuroRouteError):
        await guard.check_and_reserve("groq", "paid-model", "paid", 0.01)


@pytest.mark.asyncio
async def test_finding_c_authoritative_spend_ledger_consistency_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p1 = tmp_path / "ledger_a.db"
    p2 = tmp_path / "ledger_b.db"
    cfg = load_config()

    # Consistent path via env var
    monkeypatch.setenv("NEUROROUTE_SPEND_LEDGER_PATH", str(p1))
    assert runtime_spend_ledger_path(cfg) == p1.resolve()

    # Conflicting env vs policy.shared_spend_ledger_path -> fail closed
    cfg.policy.shared_spend_ledger_path = str(p2)
    with pytest.raises(ValueError, match="Conflicting spend ledger path"):
        runtime_spend_ledger_path(cfg)

    # Conflicting env vs explicit per-call spend_ledger_path -> fail closed
    cfg.policy.shared_spend_ledger_path = None
    with pytest.raises(ValueError, match="Conflicting spend ledger path"):
        ProviderRegistry(cfg, spend_ledger_path=p2)

    # Consistent ProviderRegistry exposes non-secret spend_ledger diagnostic in health_models
    reg = ProviderRegistry(cfg, spend_ledger_path=p1)
    health = await reg.health_models(query_live=False)
    assert Path(health["spend_ledger"]["path"]).resolve() == p1.resolve()


@pytest.mark.asyncio
async def test_r61_finding_a_actual_failed_probe_and_blocked_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", "r6-test-operator-secret-key-32bytes!!")

    cfg = load_config()
    cfg.policy.features.vision = False
    cfg.policy.features.asr = False
    reg = ProviderRegistry(cfg, spend_ledger_path=tmp_path / "r61_a.db")
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    health_ok = {
        "models": [],
        "account_models": {},
        "independent_verifier_available": True,
        "verifier_status": {},
    }

    # 1. Actual failed generation probe (simulated provider exception, zero real network)
    reg.invoke = AsyncMock(side_effect=RuntimeError("simulated provider 500"))  # type: ignore[method-assign]
    with (
        patch.object(reg, "health_models", new=AsyncMock(return_value=health_ok)),
        patch(
            "neuroroute.eval.smoke.run_fixed_pipeline",
            new=AsyncMock(return_value=_dummy_resp("Paris", abstained=False)),
        ),
        patch(
            "neuroroute.eval.smoke.run_adaptive",
            new=AsyncMock(return_value=_dummy_resp("", abstained=True)),
        ),
    ):
        res_fail = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=50)
    assert res_fail["status"] == "FAILED"
    assert any(c.startswith("probe:") for c in res_fail["failed_checks"])

    # 2. Blocked generation probe (PAID_PROVIDER_BLOCKED)
    reg.invoke = AsyncMock(  # type: ignore[method-assign]
        side_effect=NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED, "paid_dispatch_not_supported", status_code=403
        )
    )
    with (
        patch.object(reg, "health_models", new=AsyncMock(return_value=health_ok)),
        patch(
            "neuroroute.eval.smoke.run_fixed_pipeline",
            new=AsyncMock(return_value=_dummy_resp("Paris", abstained=False)),
        ),
        patch(
            "neuroroute.eval.smoke.run_adaptive",
            new=AsyncMock(return_value=_dummy_resp("", abstained=True)),
        ),
    ):
        res_blk = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=50)
    assert res_blk["status"] == "BLOCKED"
    assert any(c.startswith("probe:") for c in res_blk["blocked_checks"])


@pytest.mark.asyncio
async def test_r61_finding_b_unsigned_billing_evidence_cannot_claim_provider_certified(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import BillingVerificationEvidence

    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=tmp_path / "r61_b.db")
    now = datetime.now(UTC)
    ev = BillingVerificationEvidence(
        provider="groq",
        model_id=cfg.models.tiers["S"].model_id,
        verified_billing="free",
        source="provider_billing_api",
        verified_at=now,
        expires_at=now + timedelta(hours=1),
        free_rpm_limit=30,
        free_rpd_limit=1000,
        free_tpm_limit=100000,
    )
    reg.record_billing_verification(ev)
    info = reg.spend_guard.get_billing_verification("groq", cfg.models.tiers["S"].model_id, now=now)
    assert info["provider_billing_independently_verified"] is False
    assert info.get("provider_certified") is False
    assert info["billing_classification"] == "source_asserted_unverified"

    health = await reg.health_models(query_live=False)
    assert health["verifier_status"]["provider_certified"] is False
    assert health["verifier_status"]["provider_billing_independently_verified"] is False


@pytest.mark.asyncio
async def test_r61_finding_c_authoritative_only_env_and_per_call_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p_auth = tmp_path / "auth_only.db"
    p_other = tmp_path / "other.db"

    # 1. Authoritative-only policy path must be used as actual ledger_path (never temp DB)
    cfg = load_config()
    cfg.policy.shared_spend_ledger_path = None
    cfg.policy.authoritative_spend_ledger_path = str(p_auth)
    reg = ProviderRegistry(cfg)
    health = await reg.health_models(query_live=False)
    assert Path(health["spend_ledger"]["path"]).resolve() == p_auth.resolve()
    assert Path(reg.spend_guard.ledger_path).resolve() == p_auth.resolve()
    assert health["spend_ledger"]["ledger_id"] == reg.spend_guard.ledger_id

    # 2. Conflicting spend_ledger_path vs policy.authoritative_spend_ledger_path -> fail closed
    with pytest.raises(ValueError, match="Conflicting spend ledger path"):
        ProviderRegistry(cfg, spend_ledger_path=p_other)

    # 3. NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER reconciled & conflicting -> fail closed
    monkeypatch.setenv("NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER", str(p_other))
    with pytest.raises(ValueError, match="Conflicting spend ledger path"):
        runtime_spend_ledger_path(cfg)

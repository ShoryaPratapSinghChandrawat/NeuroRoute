"""Round 5 adversarial Red/Green suite for Solo Operator LIVE Readiness (items 1-24)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import neuroroute.providers.base as base_mod
import pytest
from fastapi.testclient import TestClient
from neuroroute.cli import main as cli_main
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.eval.preflight import lock_path_for, run_preflight
from neuroroute.eval.run_eval import run_full_validation_eval
from neuroroute.eval.smoke import run_smoke_test
from neuroroute.main import create_app
from neuroroute.providers.base import (
    BillingVerificationEvidence,
    GenerationRequest,
    PaidSpendGuard,
    TokenBoundResult,
    compute_request_digest,
    issue_signed_pricing_attestation,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.registry import ProviderRegistry

_OP_KEY_A = "OpKey-Random-32Bytes-Material-Alpha-9876543210!"
_OP_KEY_B = "OpKey-Different-32Bytes-Material-Beta-1234567890!"


def _require(mod: Any, name: str) -> Any:
    val = getattr(mod, name, None)
    if val is None:
        pytest.fail(f"Round 5 symbol {mod.__name__}.{name} is missing")
    return val


def _setup_cli_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, key: str | None = _OP_KEY_A
) -> Path:
    ledger_db = tmp_path / "op_spend_ledger.db"
    monkeypatch.setenv("NEUROROUTE_SHARED_SPEND_LEDGER", str(ledger_db))
    if key is None:
        monkeypatch.delenv("NEUROROUTE_ATTEST_KEY", raising=False)
    else:
        monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", key)
    return ledger_db


# ---------------------------------------------------------------------------
# 1. Valid FREE billing attestation accepted (and separate from pricing roots)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_01_valid_free_billing_attestation_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _require(base_mod, "SignedBillingAttestation")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    rc = cli_main(
        [
            "attest",
            "billing",
            "--tier",
            "S",
            "--free",
            "--rpm",
            "30",
            "--rpd",
            "14400",
            "--tpm",
            "6000",
            "--source",
            "Groq console billing limits page",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "operator_attested_free" in out
    assert "local-operator-v1" in out
    assert _OP_KEY_A not in out

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c01.db", enabled=False))

    # Security boundary: NEUROROUTE_ATTEST_KEY MUST NOT become a pricing trust root
    assert "local-operator-v1" not in reg.spend_guard._pricing_trust_roots

    hm = await reg.health_models(query_live=False)
    s_entry = {m["tier"]: m for m in hm["models"]}["S"]
    assert s_entry["billing_verified"] is True
    assert s_entry["operator_attested_free"] is True
    assert s_entry["operator_attestation_valid"] is True
    assert s_entry["provider_billing_independently_verified"] is False
    assert s_entry["billing_classification"] == "operator_attested_free"
    assert s_entry["blocked_by_billing_policy"] is False


# ---------------------------------------------------------------------------
# 2. Missing key blocked
# ---------------------------------------------------------------------------
def test_r5_02_missing_key_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _setup_cli_env(monkeypatch, tmp_path, key=None)
    load_key_fn = _require(base_mod, "load_local_operator_key")
    with pytest.raises(ValueError, match="NEUROROUTE_ATTEST_KEY"):
        load_key_fn(required=True)

    rc = cli_main(
        [
            "attest",
            "billing",
            "--tier",
            "S",
            "--free",
            "--rpm",
            "30",
            "--rpd",
            "14400",
            "--tpm",
            "6000",
            "--source",
            "checked",
        ]
    )
    err = capsys.readouterr().err
    assert rc != 0
    assert "NEUROROUTE_ATTEST_KEY" in err


# ---------------------------------------------------------------------------
# 3. Incorrect / short / malformed key blocked
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_03_incorrect_and_malformed_keys_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require(base_mod, "SignedBillingAttestation")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "console verified",
            ]
        )
        == 0
    )

    # Restart with wrong key -> persisted record becomes unverified
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", _OP_KEY_B)
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    reg_wrong = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c03.db", enabled=False))
    ver_wrong = reg_wrong.spend_guard.get_billing_verification(
        cfg.models.tiers["S"].provider, cfg.models.tiers["S"].model_id, tier="S"
    )
    assert ver_wrong["verified"] is False
    assert ver_wrong["operator_attestation_valid"] is False

    # Short / malformed key rejected without disclosing key material
    short_secret = "too-short-key-999"
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", short_secret)
    load_key_fn = _require(base_mod, "load_local_operator_key")
    with pytest.raises(ValueError) as exc_short:
        load_key_fn(required=True)
    assert short_secret not in str(exc_short.value)


# ---------------------------------------------------------------------------
# 4. Tampered signature / tampered SQLite record blocked
# ---------------------------------------------------------------------------
def test_r5_04_tampered_signature_and_db_row_blocked(tmp_path: Path) -> None:
    issue_fn = _require(base_mod, "issue_signed_billing_attestation")
    now = datetime.now(UTC)
    db = tmp_path / "r5_04.db"
    guard = PaidSpendGuard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=db,
        billing_trust_roots={"local-operator-v1": _OP_KEY_A.encode("utf-8")},
    )
    att = issue_fn(
        attestation_id="att_b_tamper",
        key_id="local-operator-v1",
        secret_key=_OP_KEY_A.encode("utf-8"),
        tier="S",
        provider="groq",
        model_id="llama-3.1-8b-instant",
        source_note="groq console",
        free_rpm_limit=30,
        free_rpd_limit=14400,
        free_tpm_limit=6000,
        verified_at=now,
        expires_at=now + timedelta(hours=1),
    )

    flipped = "0" if att.signature_hex[0] != "0" else "1"
    bad_sig = att.model_copy(update={"signature_hex": flipped + att.signature_hex[1:]})
    with pytest.raises(ValueError, match="Attestation signature verification failed"):
        guard.record_billing_attestation(bad_sig, now=now)

    # Valid save followed by out-of-band SQLite quota tampering -> fails verification on read
    guard.record_billing_attestation(att, now=now)
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "UPDATE billing_verifications SET free_tpm_limit = 9999999 WHERE tier = 'S'"
        )
        conn.commit()
    res = guard.get_billing_verification("groq", "llama-3.1-8b-instant", tier="S", now=now)
    assert res["verified"] is False
    assert res["operator_attestation_valid"] is False


# ---------------------------------------------------------------------------
# 5. Expired attestation blocked
# ---------------------------------------------------------------------------
def test_r5_05_expired_attestation_blocked(tmp_path: Path) -> None:
    issue_fn = _require(base_mod, "issue_signed_billing_attestation")
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=tmp_path / "r5_05.db",
        billing_trust_roots={"local-operator-v1": _OP_KEY_A.encode("utf-8")},
    )
    expired = issue_fn(
        attestation_id="att_b_exp",
        key_id="local-operator-v1",
        secret_key=_OP_KEY_A.encode("utf-8"),
        tier="S",
        provider="groq",
        model_id="llama-3.1-8b-instant",
        source_note="groq console",
        free_rpm_limit=30,
        free_rpd_limit=1000,
        free_tpm_limit=6000,
        verified_at=now - timedelta(hours=2),
        expires_at=now - timedelta(minutes=1),
    )
    with pytest.raises(ValueError, match="expired"):
        guard.record_billing_attestation(expired, now=now)

    short_lived = issue_fn(
        attestation_id="att_b_short",
        key_id="local-operator-v1",
        secret_key=_OP_KEY_A.encode("utf-8"),
        tier="S",
        provider="groq",
        model_id="llama-3.1-8b-instant",
        source_note="groq console",
        free_rpm_limit=30,
        free_rpd_limit=1000,
        free_tpm_limit=6000,
        verified_at=now,
        expires_at=now + timedelta(minutes=5),
    )
    guard.record_billing_attestation(short_lived, now=now)
    after_exp = guard.get_billing_verification(
        "groq", "llama-3.1-8b-instant", tier="S", now=now + timedelta(minutes=6)
    )
    assert after_exp["verified"] is False
    assert after_exp["expired"] is True


# ---------------------------------------------------------------------------
# 6. Future-dated attestation blocked
# ---------------------------------------------------------------------------
def test_r5_06_future_dated_attestation_blocked(tmp_path: Path) -> None:
    issue_fn = _require(base_mod, "issue_signed_billing_attestation")
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=tmp_path / "r5_06.db",
        billing_trust_roots={"local-operator-v1": _OP_KEY_A.encode("utf-8")},
    )
    future_att = issue_fn(
        attestation_id="att_b_future",
        key_id="local-operator-v1",
        secret_key=_OP_KEY_A.encode("utf-8"),
        tier="S",
        provider="groq",
        model_id="llama-3.1-8b-instant",
        source_note="groq console",
        free_rpm_limit=30,
        free_rpd_limit=1000,
        free_tpm_limit=6000,
        verified_at=now + timedelta(minutes=10),
        expires_at=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="future"):
        guard.record_billing_attestation(future_att, now=now)


# ---------------------------------------------------------------------------
# 7. Wrong provider / model / tier binding & cross-domain replay blocked
# ---------------------------------------------------------------------------
def test_r5_07_wrong_provider_model_tier_binding_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    # CLI refuses mismatched --provider or --model-id against tier S
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--provider",
                "openrouter",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "check",
            ]
        )
        != 0
    )
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--model-id",
                "wrong/model",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "check",
            ]
        )
        != 0
    )

    # Attesting tier S does NOT verify tier M or a different model
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "30",
                "--rpd",
                "14400",
                "--tpm",
                "6000",
                "--source",
                "groq console",
            ]
        )
        == 0
    )
    cfg = load_config()
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c07.db", enabled=False))
    assert (
        reg.spend_guard.get_billing_verification(
            cfg.models.tiers["M"].provider, cfg.models.tiers["M"].model_id, tier="M"
        )["verified"]
        is False
    )
    assert (
        reg.spend_guard.get_billing_verification(
            cfg.models.tiers["S"].provider, "different-model-id", tier="S"
        )["verified"]
        is False
    )

    # Unsigned local_operator source via record_billing_verification rejected
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="Unsigned operator billing"):
        reg.record_billing_verification(
            BillingVerificationEvidence(
                provider="groq",
                model_id="llama-3.1-8b-instant",
                verified_billing="free",
                source="local_operator_attestation",
                verified_at=now,
                expires_at=now + timedelta(hours=1),
            )
        )


# ---------------------------------------------------------------------------
# 8. Paid catalogue entry cannot be attested as FREE
# ---------------------------------------------------------------------------
def test_r5_08_paid_catalogue_entry_refused_free_attestation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")
    _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    # 1. Configured tier billing='paid' refused
    cfg1 = load_config()
    cfg1.policy.shared_spend_ledger_path = str(tmp_path / "p8a.db")
    cfg1.models.tiers["S"].billing = "paid"
    reg1 = ProviderRegistry(cfg1, cache=ResponseCache(tmp_path / "c8a.db", enabled=False))
    with pytest.raises(ValueError, match="paid"):
        attest_fn(cfg1, reg1.spend_guard, tier="S", rpm=10, rpd=100, tpm=1000, source_note="try")

    # 2. Positive USD price in config refused even if billing='unknown'
    cfg2 = load_config()
    cfg2.policy.shared_spend_ledger_path = str(tmp_path / "p8b.db")
    cfg2.models.tiers["S"].billing = "unknown"
    cfg2.models.tiers["S"].usd_per_1k_in = 0.005
    reg2 = ProviderRegistry(cfg2, cache=ResponseCache(tmp_path / "c8b.db", enabled=False))
    with pytest.raises(ValueError, match="paid"):
        attest_fn(cfg2, reg2.spend_guard, tier="S", rpm=10, rpd=100, tpm=1000, source_note="try")

    # 3. Authoritative known paid model catalog entry (e.g. openai/gpt-4o) refused
    cfg3 = load_config()
    cfg3.policy.shared_spend_ledger_path = str(tmp_path / "p8c.db")
    cfg3.models.tiers["S"].provider = "openrouter"
    cfg3.models.tiers["S"].model_id = "openai/gpt-4o"
    cfg3.models.tiers["S"].billing = "unknown"
    reg3 = ProviderRegistry(cfg3, cache=ResponseCache(tmp_path / "c8c.db", enabled=False))
    with pytest.raises(ValueError, match="paid"):
        attest_fn(cfg3, reg3.spend_guard, tier="S", rpm=10, rpd=100, tpm=1000, source_note="try")

    # 4. --free omitted on CLI fails
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "check",
            ]
        )
        != 0
    )


# ---------------------------------------------------------------------------
# 9. Invalid quota values, empty source, and invalid TTL rejected
# ---------------------------------------------------------------------------
def test_r5_09_invalid_quotas_source_and_ttl_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require(base_mod, "SignedBillingAttestation")
    _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    # Zero / negative quotas rejected
    for flag in ("--rpm", "--rpd", "--tpm"):
        args = [
            "attest",
            "billing",
            "--tier",
            "S",
            "--free",
            "--rpm",
            "0" if flag == "--rpm" else "10",
            "--rpd",
            "0" if flag == "--rpd" else "100",
            "--tpm",
            "0" if flag == "--tpm" else "1000",
            "--source",
            "check",
        ]
        assert cli_main(args) != 0

    # Empty / whitespace source rejected
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "   ",
            ]
        )
        != 0
    )

    # Excessive TTL > 86400s rejected
    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "10",
                "--rpd",
                "100",
                "--tpm",
                "1000",
                "--source",
                "check",
                "--ttl-s",
                "999999",
            ]
        )
        != 0
    )


# ---------------------------------------------------------------------------
# 10. Key never appears in stdout, stderr, logs, or SQLite DB
# ---------------------------------------------------------------------------
def test_r5_10_key_never_appears_in_outputs_or_sqlite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _require(base_mod, "SignedBillingAttestation")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)

    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "30",
                "--rpd",
                "14400",
                "--tpm",
                "6000",
                "--source",
                "console verified",
            ]
        )
        == 0
    )
    assert cli_main(["health", "--models"]) == 0
    captured = capsys.readouterr()
    assert _OP_KEY_A not in captured.out
    assert _OP_KEY_A not in captured.err

    raw_db = ledger_db.read_bytes()
    assert _OP_KEY_A.encode("utf-8") not in raw_db


# ---------------------------------------------------------------------------
# 11. Free TPM/RPM/RPD controls remain enforced on operator-attested tiers
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_11_operator_attested_free_quotas_enforced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")
    _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "r5_11.db")
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].model_id = "qwen/qwen3-8b:free"
    cfg.models.tiers["S"].billing = "unknown"

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c11.db", enabled=False))
    attest_fn(
        cfg,
        reg.spend_guard,
        tier="S",
        rpm=1,
        rpd=10,
        tpm=500,
        source_note="openrouter models verified",
    )
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "qwen/qwen3-8b:free",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.0},
                },
            )
        ),
        spend_guard=reg.spend_guard,
    )
    res1 = await reg.invoke(
        "S",
        GenerationRequest(
            messages=[{"role": "user", "content": "q1"}], max_tokens=20, cache_namespace="k1"
        ),
        strict_live=True,
        allow_mock_fallback=False,
    )
    assert res1.text == "ok"
    assert reg.spend_guard.spent_usd == 0.0

    # Second request within same minute violates attested RPM=1 quota
    with pytest.raises(NeuroRouteError) as exc_rpm:
        await reg.invoke(
            "S",
            GenerationRequest(
                messages=[{"role": "user", "content": "q2"}], max_tokens=20, cache_namespace="k2"
            ),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_rpm.value.code == ErrorCode.RATE_LIMITED


# ---------------------------------------------------------------------------
# 12-16. Smoke capability attestation checks (exact, failed, empty, list-only, fallback)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_12_smoke_exact_model_generation_creates_capability_and_verifier_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.features.vision = False
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].model_id = "qwen/qwen-2.5-7b-instruct:free"
    cfg.models.tiers["S"].family = "qwen"
    cfg.models.tiers["S"].billing = "unknown"
    cfg.models.tiers["M"].provider = "openrouter"
    cfg.models.tiers["M"].model_id = "qwen/qwen-2.5-72b-instruct:free"
    cfg.models.tiers["M"].family = "qwen"
    cfg.models.tiers["M"].billing = "unknown"
    cfg.models.tiers["L"].provider = "openrouter"
    cfg.models.tiers["L"].model_id = "deepseek/deepseek-r1:free"
    cfg.models.tiers["L"].family = "deepseek"
    cfg.models.tiers["L"].billing = "unknown"
    cfg.models.tiers["V"].provider = "gemini"
    cfg.models.tiers["V"].model_id = "gemini-2.5-flash"
    cfg.models.tiers["V"].family = "gemini"
    cfg.models.tiers["V"].billing = "unknown"

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c12.db", enabled=False))
    for t_name in ("S", "M", "L", "V"):
        attest_fn(
            cfg,
            reg.spend_guard,
            tier=t_name,
            rpm=30,
            rpd=1000,
            tpm=100000,
            source_note=f"verified {t_name} free",
        )

    or_models = [
        "qwen/qwen-2.5-7b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
        "deepseek/deepseek-r1:free",
    ]

    def _or_http(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"is_free_tier": True}})
        if path.endswith("/models/user") or path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in or_models]})
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": body.get("model", ""),
                "choices": [{"message": {"content": "CONFIDENCE: 0.90\nOK verified answer."}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 6, "cost": 0.0},
            },
        )

    def _gem_http(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"models": [{"name": "models/gemini-2.5-flash"}]},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"correct": true, "confidence": 0.91}'}]}}
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            },
        )

    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(_or_http),
        spend_guard=reg.spend_guard,
    )
    reg.providers["gemini"] = GeminiProvider(
        api_key="gem-test-key",
        transport=httpx.MockTransport(_gem_http),
    )

    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    res = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=20)
    assert res["status"] == "COMPLETED"
    assert res["calls_used"] <= 20
    assert res["independent_verifier_available"] is True
    assert res["verifier_status"]["generation_capability_verified"] is True
    assert res["verifier_status"]["operator_attested_free"] is True

    # Verify attestation DB stores hashes, NOT raw prompt/response text
    with sqlite3.connect(str(ledger_db)) as conn:
        rows = conn.execute(
            "SELECT attestation_json FROM generation_capabilities"
        ).fetchall()
    assert len(rows) >= 2
    blob = "\n".join(r[0] for r in rows)
    assert "CONFIDENCE: 0.90" not in blob
    assert _OP_KEY_A not in blob


@pytest.mark.asyncio
async def test_r5_13_to_16_failed_empty_list_only_and_fallback_never_certify(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.features.vision = False
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].model_id = "qwen/qwen-2.5-7b-instruct:free"
    cfg.models.tiers["S"].billing = "unknown"
    cfg.models.tiers["M"].provider = "openrouter"
    cfg.models.tiers["M"].model_id = "qwen/qwen-2.5-72b-instruct:free"
    cfg.models.tiers["M"].billing = "unknown"
    cfg.models.tiers["L"].provider = "openrouter"
    cfg.models.tiers["L"].model_id = "deepseek/deepseek-r1:free"
    cfg.models.tiers["L"].family = "deepseek"
    cfg.models.tiers["L"].billing = "unknown"
    cfg.models.tiers["L"].fallback_chain = ["M"]
    cfg.models.tiers["V"].provider = "gemini"
    cfg.models.tiers["V"].model_id = "gemini-2.5-flash"
    cfg.models.tiers["V"].family = "gemini"
    cfg.models.tiers["V"].billing = "unknown"

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c13.db", enabled=False))
    for t_name in ("S", "M", "L", "V"):
        attest_fn(
            cfg, reg.spend_guard, tier=t_name, rpm=30, rpd=1000, tpm=100000, source_note="ok"
        )

    or_ids = [
        "qwen/qwen-2.5-7b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
        "deepseek/deepseek-r1:free",
    ]

    def _or_weird_http(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/key"):
            return httpx.Response(200, json={"data": {"is_free_tier": True}})
        if path.endswith("/models/user") or path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in or_ids]})
        body = json.loads(request.content.decode("utf-8"))
        mid = body.get("model", "")
        if mid == "deepseek/deepseek-r1:free":
            return httpx.Response(400, json={"error": "primary L failed"})
        if mid == "qwen/qwen-2.5-7b-instruct:free":
            return httpx.Response(400, json={"error": "S failed"})
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen-2.5-72b-instruct:free",
                "choices": [{"message": {"content": "fallback M answer"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "cost": 0.0},
            },
        )

    def _gem_empty_http(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash"}]})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "   \n  "}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 0},
            },
        )

    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(_or_weird_http),
        spend_guard=reg.spend_guard,
    )
    reg.providers["gemini"] = GeminiProvider(
        api_key="gem-test-key",
        transport=httpx.MockTransport(_gem_empty_http),
    )

    # 15. Model-list success alone leaves capability unverified
    hm_list_only = await reg.health_models(query_live=True)
    assert hm_list_only["verifier_status"]["generation_capability_verified"] is False
    assert hm_list_only["independent_verifier_available"] is False

    # 13, 14, 16:
    # - L fails primary and falls back to M (returns M's model_id) -> L must NOT be certified!
    # - V returns empty whitespace text -> V must NOT be certified!
    # - S fails completely -> S must NOT be certified!
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    res = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=4)
    assert res["independent_verifier_available"] is False
    assert (
        reg.spend_guard.get_generation_capability("openrouter", "deepseek/deepseek-r1:free")[
            "verified"
        ]
        is False
    )
    assert (
        reg.spend_guard.get_generation_capability("gemini", "gemini-2.5-flash")["verified"]
        is False
    )
    assert (
        reg.spend_guard.get_generation_capability("openrouter", "qwen/qwen-2.5-7b-instruct:free")[
            "verified"
        ]
        is False
    )


# ---------------------------------------------------------------------------
# 17. smoke --dry-run creates no evidence
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_17_smoke_dry_run_creates_no_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    cfg = load_config()
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c17.db", enabled=False))
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    res = await run_smoke_test(cfg, reg, ret, dry_run=True, max_live_calls=5)
    assert res["dry_run"] is True
    with sqlite3.connect(str(ledger_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM generation_capabilities").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM billing_verifications").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# 18 & 19. App restart with same key verifies; missing/wrong key makes unverified
# ---------------------------------------------------------------------------
def test_r5_18_and_19_restart_persistence_same_vs_wrong_or_missing_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    issue_cap_fn = _require(base_mod, "issue_signed_capability_attestation")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "auto")

    assert (
        cli_main(
            [
                "attest",
                "billing",
                "--tier",
                "S",
                "--free",
                "--rpm",
                "30",
                "--rpd",
                "14400",
                "--tpm",
                "6000",
                "--source",
                "console verified",
            ]
        )
        == 0
    )

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    reg_init = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c18.db", enabled=False))
    now = datetime.now(UTC)
    s_cfg = cfg.models.tiers["S"]
    reg_init.record_generation_capability_attestation(
        issue_cap_fn(
            attestation_id="cap_restart_s",
            key_id="local-operator-v1",
            secret_key=_OP_KEY_A.encode("utf-8"),
            provider=s_cfg.provider,
            model_id=s_cfg.model_id,
            capable=True,
            status="verified",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256="1" * 64,
            probe_response_digest_sha256="2" * 64,
            verified_at=now,
            expires_at=now + timedelta(minutes=30),
        ),
        now=now,
    )

    # 18. App startup (fresh FastAPI app simulating process restart) with SAME key verifies
    with TestClient(create_app(cfg)) as client_ok:
        data_ok = client_ok.get("/api/health").json()
    s_ok = {m["tier"]: m for m in data_ok["models"]}["S"]
    assert s_ok["operator_attested_free"] is True
    assert s_ok["operator_attestation_valid"] is True
    assert s_ok["generation_capability_verified"] is True

    # 19a. Missing key -> unverified on startup
    monkeypatch.delenv("NEUROROUTE_ATTEST_KEY", raising=False)
    with TestClient(create_app(cfg)) as client_missing:
        data_miss = client_missing.get("/api/health").json()
    s_miss = {m["tier"]: m for m in data_miss["models"]}["S"]
    assert s_miss["operator_attested_free"] is False
    assert s_miss["operator_attestation_valid"] is False
    assert s_miss["generation_capability_verified"] is False
    assert data_miss["independent_verifier_available"] is False

    # 19b. Wrong key -> unverified on startup
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", _OP_KEY_B)
    with TestClient(create_app(cfg)) as client_wrong:
        data_wrong = client_wrong.get("/api/health").json()
    s_wrong = {m["tier"]: m for m in data_wrong["models"]}["S"]
    assert s_wrong["operator_attested_free"] is False
    assert s_wrong["operator_attestation_valid"] is False
    assert s_wrong["generation_capability_verified"] is False
    assert data_wrong["independent_verifier_available"] is False


# ---------------------------------------------------------------------------
# 20, 21, 22. Paid dispatch hard-disabled across invoke, registry stream, OR stream
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_20_to_22_paid_dispatch_hard_disabled_everywhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require(base_mod, "SignedBillingAttestation")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("NEUROROUTE_ALLOW_PAID_PROVIDERS", "1")
    monkeypatch.setenv("NEUROROUTE_MAX_ACTUAL_COST_USD", "10.0")
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", _OP_KEY_A)

    p_secret = b"synthetic-external-pricing-secret"
    p_roots = {"ext-p-k1": p_secret}
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 10.0
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "r5_20_paid.db")
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].model_id = "openai/gpt-4o"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].max_input_tokens = 4096

    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "c20.db", enabled=False),
        pricing_trust_roots=p_roots,
    )
    now = datetime.now(UTC)
    reg.record_pricing_attestation(
        issue_signed_pricing_attestation(
            attestation_id="att_p_hard_disable",
            key_id="ext-p-k1",
            secret_key=p_secret,
            provider="openrouter",
            model_id="openai/gpt-4o",
            usd_per_1k_in=0.005,
            usd_per_1k_out=0.015,
            max_input_tokens=4096,
            source_artifact_id="ext_snap",
            source_digest_sha256="c" * 64,
            verified_at=now,
            effective_date=now,
            expires_at=now + timedelta(hours=1),
        )
    )

    http_calls = {"n": 0}
    or_prov = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(
            lambda _r: http_calls.__setitem__("n", http_calls["n"] + 1)
            or httpx.Response(200, json={"choices": [{"message": {"content": "leaked"}}]})
        ),
        spend_guard=reg.spend_guard,
    )

    async def _exact_count(req: GenerationRequest) -> TokenBoundResult:
        return TokenBoundResult(
            tokens=12,
            bound_kind="exact_provider_count",
            provider="openrouter",
            model_id=req.model_id,
            request_digest_sha256=compute_request_digest(
                "openrouter", req.model_id, req.messages
            ),
            estimation_mode="exact_provider_count",
        )

    or_prov.count_input_tokens = _exact_count  # type: ignore[method-assign]
    reg.providers["openrouter"] = or_prov

    req = GenerationRequest(
        model_id="openai/gpt-4o",
        billing="paid",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=20,
    )

    # 20. Registry invocation blocked
    with pytest.raises(NeuroRouteError) as exc_inv:
        await reg.invoke("S", req, strict_live=True, allow_mock_fallback=False)
    assert exc_inv.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert "paid_dispatch_not_supported" in exc_inv.value.message

    # 21. Registry streaming blocked
    with pytest.raises(NeuroRouteError) as exc_rstream:
        _ = [c async for c in reg.stream_generate("S", req, strict_live=True)]
    assert exc_rstream.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert "paid_dispatch_not_supported" in exc_rstream.value.message

    # 22. Direct OpenRouter guarded streaming blocked (with and without tier_config)
    with pytest.raises(NeuroRouteError) as exc_dstream:
        _ = [
            c
            async for c in or_prov.stream_generate(
                req, tier_config=cfg.models.tiers["S"]
            )
        ]
    assert exc_dstream.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert "paid_dispatch_not_supported" in exc_dstream.value.message
    assert http_calls["n"] == 0


# ---------------------------------------------------------------------------
# 23. Preflight & val dry-run consume verified local operator & generation attestations
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_23_preflight_and_eval_dry_run_consume_attestations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    issue_cap_fn = _require(base_mod, "issue_signed_capability_attestation")
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")

    # Minimal isolated repo copy for preflight testing
    base_root = load_config().project_root
    repo = tmp_path / "repo"
    (repo / "config" / "prompts").mkdir(parents=True)
    for fn in ("models.yaml", "policy.yaml", "retrieval.yaml"):
        (repo / "config" / fn).write_text(
            (base_root / "config" / fn).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (repo / "backend" / "data" / "eval").mkdir(parents=True)
    for fn in ("dataset.jsonl", "dataset_meta.json"):
        (repo / "backend" / "data" / "eval" / fn).write_text(
            (base_root / "backend" / "data" / "eval" / fn).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    (repo / "backend" / "data" / "kb_docs").mkdir(parents=True)
    for kb in (base_root / "backend" / "data" / "kb_docs").glob("*"):
        if kb.is_file():
            (repo / "backend" / "data" / "kb_docs" / kb.name).write_bytes(kb.read_bytes())

    ledger_db = tmp_path / "pf_spend.db"
    monkeypatch.setenv("NEUROROUTE_SHARED_SPEND_LEDGER", str(ledger_db))
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", _OP_KEY_A)
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gem")

    cfg = load_config(project_root=repo)
    cfg.models.tiers["L"].model_id = "qwen/qwen-2.5-72b-instruct"
    cfg.models.tiers["L"].family = "qwen"
    reg = ProviderRegistry(cfg, spend_ledger_path=ledger_db)
    now = datetime.now(UTC)

    attest_fn(
        cfg, reg.spend_guard, tier="L", rpm=30, rpd=1000, tpm=10000, source_note="verified L"
    )
    attest_fn(
        cfg, reg.spend_guard, tier="V", rpm=15, rpd=1500, tpm=100000, source_note="verified V"
    )
    for t_name in ("L", "V"):
        t_cfg = cfg.models.tiers[t_name]
        reg.record_generation_capability_attestation(
            issue_cap_fn(
                attestation_id=f"cap_pf_{t_name}",
                key_id="local-operator-v1",
                secret_key=_OP_KEY_A.encode("utf-8"),
                provider=t_cfg.provider,
                model_id=t_cfg.model_id,
                capable=True,
                status="verified",
                probe_mode="bounded_generation_probe",
                probe_request_digest_sha256="1" * 64,
                probe_response_digest_sha256="2" * 64,
                verified_at=now,
                expires_at=now + timedelta(minutes=30),
            ),
            now=now,
        )

    pf_ok = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    lr = pf_ok.get("live_readiness")
    assert lr is not None
    assert "L" in lr["operator_attestation_valid_tiers"]
    assert "V" in lr["operator_attestation_valid_tiers"]
    assert "L" in lr["generation_capability_verified_tiers"]
    assert "V" in lr["generation_capability_verified_tiers"]
    assert lr["verifier_pair_attested"] is True
    assert not lock_path_for(repo, "live").exists()

    # Wrong key causes preflight to detect unverified state & report blockers
    monkeypatch.setenv("NEUROROUTE_ATTEST_KEY", _OP_KEY_B)
    pf_bad = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    lr_bad = pf_bad["live_readiness"]
    assert lr_bad["verifier_pair_attested"] is False
    assert lr_bad["operator_attestation_valid_tiers"] == []
    assert lr_bad["generation_capability_verified_tiers"] == []
    assert lr_bad["blockers"]

    ret = HybridRetriever(
        repo / "backend" / "data" / "kb_docs",
        repo / "backend" / "data" / "index",
        cfg.retrieval,
    )
    dry_val = await run_full_validation_eval(
        cfg, reg, ret, provider_mode="live", dry_run=True
    )
    assert "live_readiness" in dry_val
    assert dry_val["live_readiness"]["blockers"]


# ---------------------------------------------------------------------------
# 24. Independent verifier readiness remains False when L/V families collide
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r5_24_independent_verifier_false_on_lv_family_collision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attest_fn = _require(base_mod, "attest_free_billing_for_tier")
    issue_cap_fn = _require(base_mod, "issue_signed_capability_attestation")
    ledger_db = _setup_cli_env(monkeypatch, tmp_path, key=_OP_KEY_A)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.features.vision = False
    cfg.policy.shared_spend_ledger_path = str(ledger_db)
    cfg.models.tiers["L"].provider = "openrouter"
    cfg.models.tiers["L"].model_id = "meta-llama/llama-3.3-70b-instruct:free"
    cfg.models.tiers["L"].family = "llama"
    cfg.models.tiers["L"].billing = "unknown"
    # Same underlying Llama family disguised with a different YAML label!
    cfg.models.tiers["V"].provider = "gemini"
    cfg.models.tiers["V"].model_id = "meta-llama/llama-3.1-8b-instruct:free"
    cfg.models.tiers["V"].family = "disguised-other-family"
    cfg.models.tiers["V"].billing = "unknown"

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "c24.db", enabled=False))
    now = datetime.now(UTC)
    attest_fn(
        cfg, reg.spend_guard, tier="L", rpm=30, rpd=1000, tpm=10000, source_note="verified L"
    )
    attest_fn(
        cfg, reg.spend_guard, tier="V", rpm=30, rpd=1000, tpm=10000, source_note="verified V"
    )
    for t_name in ("L", "V"):
        t_cfg = cfg.models.tiers[t_name]
        reg.record_generation_capability_attestation(
            issue_cap_fn(
                attestation_id=f"cap_24_{t_name}",
                key_id="local-operator-v1",
                secret_key=_OP_KEY_A.encode("utf-8"),
                provider=t_cfg.provider,
                model_id=t_cfg.model_id,
                capable=True,
                status="verified",
                probe_mode="bounded_generation_probe",
                probe_request_digest_sha256="1" * 64,
                probe_response_digest_sha256="2" * 64,
                verified_at=now,
                expires_at=now + timedelta(minutes=30),
            ),
            now=now,
        )

    reg.providers["openrouter"].list_user_models = AsyncMock(  # type: ignore[method-assign]
        return_value=[{"id": cfg.models.tiers["L"].model_id}]
    )
    reg.providers["openrouter"].get_key_info = AsyncMock(return_value={"valid": True})  # type: ignore[method-assign]
    reg.providers["gemini"].list_models = AsyncMock(  # type: ignore[method-assign]
        return_value=[cfg.models.tiers["V"].model_id]
    )

    hm = await reg.health_models(query_live=True)
    vs = hm["verifier_status"]
    assert vs["operator_attested_free"] is True
    assert vs["generation_capability_verified"] is True
    assert vs["generator_verifier_families_independent"] is False
    assert vs["operational_available"] is False
    assert hm["independent_verifier_available"] is False
    assert json.dumps(hm)  # sanity serializable

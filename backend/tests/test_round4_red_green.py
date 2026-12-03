"""Round 4 adversarial Red/Green suite for F4-A..E (financial safety) and F7 (verifier)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import neuroroute.providers.base as base_mod
import pytest
from neuroroute.core.config import ModelTierConfig, load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.providers.base import (
    BillingVerificationEvidence,
    GenerationCapabilityEvidence,
    GenerationRequest,
    PaidSpendGuard,
    PricingVerificationEvidence,
    compute_max_request_cost_usd,
    compute_upper_bound_input_tokens,
    estimate_conservative_input_tokens,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.registry import ProviderRegistry
from PIL import Image

_PRICING_KEY_ID = "r4-pricing-k1"
_PRICING_SECRET = b"r4-pricing-hmac-secret-test-key-01"
_PRICING_ROOTS: dict[str, bytes] = {_PRICING_KEY_ID: _PRICING_SECRET}

_CAP_KEY_ID = "r4-cap-k1"
_CAP_SECRET = b"r4-capability-hmac-secret-test-key-01"
_CAP_ROOTS: dict[str, bytes] = {_CAP_KEY_ID: _CAP_SECRET}


def _require_attr(mod: Any, name: str) -> Any:
    val = getattr(mod, name, None)
    if val is None:
        pytest.fail(f"Round 4 symbol {mod.__name__}.{name} is missing")
    return val


def _make_guard(*args: Any, **kwargs: Any) -> PaidSpendGuard:
    sig_params = inspect.signature(PaidSpendGuard.__init__).parameters
    filtered = {k: v for k, v in kwargs.items() if k in sig_params}
    return PaidSpendGuard(*args, **filtered)


def _make_registry(cfg: Any, **kwargs: Any) -> ProviderRegistry:
    sig_params = inspect.signature(ProviderRegistry.__init__).parameters
    filtered = {k: v for k, v in kwargs.items() if k in sig_params}
    return ProviderRegistry(cfg, **filtered)


def _seed_test_reservation(
    db_path: Path,
    reservation_id: str,
    provider: str,
    model_id: str,
    reserved_usd: float,
) -> None:
    ts = datetime.now(UTC).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE ledger_state SET reserved_usd = reserved_usd + ? WHERE id = 1",
            (reserved_usd,),
        )
        conn.execute(
            "INSERT INTO reservations (reservation_id, provider, model_id, billing, "
            "reserved_usd, actual_usd, dispatched, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'paid', ?, NULL, 0, 'reserved', ?, ?)",
            (reservation_id, provider, model_id, reserved_usd, ts, ts),
        )
        conn.commit()


def _sign_pricing(
    *,
    provider: str = "openrouter",
    model_id: str = "openai/gpt-4o",
    usd_per_1k_in: float = 0.01,
    usd_per_1k_out: float = 0.02,
    usd_per_1k_reasoning: float | None = None,
    usd_per_image: float | None = None,
    max_input_tokens: int = 4096,
    now: datetime | None = None,
    verified_at: datetime | None = None,
    effective_date: datetime | None = None,
    expires_at: datetime | None = None,
    key_id: str = _PRICING_KEY_ID,
    secret_key: bytes = _PRICING_SECRET,
) -> Any:
    issue_fn = _require_attr(base_mod, "issue_signed_pricing_attestation")
    ts = now or datetime.now(UTC)
    return issue_fn(
        attestation_id=f"att_p_{provider}_{model_id}_{int(ts.timestamp())}",
        key_id=key_id,
        secret_key=secret_key,
        provider=provider,
        model_id=model_id,
        usd_per_1k_in=usd_per_1k_in,
        usd_per_1k_out=usd_per_1k_out,
        usd_per_1k_reasoning=usd_per_1k_reasoning,
        usd_per_image=usd_per_image,
        max_input_tokens=max_input_tokens,
        source_artifact_id="snapshot_r4_test",
        source_digest_sha256="b" * 64,
        verified_at=verified_at or ts,
        effective_date=effective_date or ts,
        expires_at=expires_at or (ts + timedelta(hours=1)),
    )


def _sign_cap(
    *,
    provider: str = "openrouter",
    model_id: str = "meta-llama/llama-3.2-3b-instruct:free",
    capable: bool = True,
    status: str = "verified",
    probe_mode: str = "bounded_generation_probe",
    now: datetime | None = None,
    verified_at: datetime | None = None,
    expires_at: datetime | None = None,
    key_id: str = _CAP_KEY_ID,
    secret_key: bytes = _CAP_SECRET,
) -> Any:
    issue_fn = _require_attr(base_mod, "issue_signed_capability_attestation")
    ts = now or datetime.now(UTC)
    return issue_fn(
        attestation_id=f"att_c_{provider}_{model_id}_{int(ts.timestamp())}",
        key_id=key_id,
        secret_key=secret_key,
        provider=provider,
        model_id=model_id,
        capable=capable,
        status=status,
        probe_mode=probe_mode,
        probe_request_digest_sha256=hashlib.sha256(b"req:ok").hexdigest(),
        probe_response_digest_sha256=hashlib.sha256(b"resp:ok").hexdigest(),
        verified_at=verified_at or ts,
        expires_at=expires_at or (ts + timedelta(minutes=30)),
    )


def _make_png_data_uri() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color="blue").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _attach_exact_mock_counter(
    provider: Any,
    *,
    tokens: int = 20,
    image_bounded: bool = True,
) -> Any:
    token_cls = _require_attr(base_mod, "TokenBoundResult")
    digest_fn = _require_attr(base_mod, "compute_request_digest")

    async def _count(req: GenerationRequest, model_id: str | None = None) -> Any:
        mid = model_id or req.model_id or ""
        return token_cls(
            tokens=tokens,
            bound_kind="exact_provider_count",
            provider=provider.name,
            model_id=mid,
            request_digest_sha256=digest_fn(
                provider.name,
                mid,
                req.messages,
                tools=req.tools,
                tool_choice=req.tool_choice,
                image_b64=req.image_b64,
            ),
            image_count=1 if req.image_b64 else 0,
            image_tokens_bounded=image_bounded if req.image_b64 else False,
            estimation_mode="exact_provider_count",
        )

    provider.count_input_tokens = _count
    return provider


# ---------------------------------------------------------------------------
# 1. Caller-created unsigned PricingVerificationEvidence rejected
# ---------------------------------------------------------------------------
def test_r4_01_rejects_unsigned_pricing_verification_even_allowlisted_source(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    guard = _make_guard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=tmp_path / "r4_01.db",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    unsigned_ev = PricingVerificationEvidence(
        provider="openrouter",
        model_id="openai/gpt-4o",
        usd_per_1k_in=0.005,
        usd_per_1k_out=0.015,
        max_input_tokens=4096,
        source="openrouter_pricing_api",
        verified_at=now,
        effective_date=now,
        expires_at=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="Unsigned PricingVerificationEvidence"):
        guard.record_pricing_verification(unsigned_ev)

    tier_cfg = ModelTierConfig(
        provider="openrouter",
        model_id="openai/gpt-4o",
        family="gpt",
        billing="paid",
        max_input_tokens=4096,
    )
    req = GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=20)
    with pytest.raises(NeuroRouteError):
        compute_max_request_cost_usd(tier_cfg, req, pricing_evidence=unsigned_ev)


# ---------------------------------------------------------------------------
# 2. Invalid / untrusted / tampered SignedPricingAttestation + tampered DB row
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_02_rejects_invalid_tampered_untrusted_pricing_attestation(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    db_path = tmp_path / "r4_02.db"
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_path,
        pricing_trust_roots=_PRICING_ROOTS,
    )

    # Untrusted key_id
    untrusted = _sign_pricing(now=now, key_id="unknown-key", secret_key=b"other-secret-value")
    with pytest.raises(ValueError, match="Untrusted attestation key_id"):
        guard.record_pricing_attestation(untrusted)

    # Known key_id with wrong secret
    wrong_sig = _sign_pricing(now=now, key_id=_PRICING_KEY_ID, secret_key=b"forged-secret-value")
    with pytest.raises(ValueError, match="Attestation signature verification failed"):
        guard.record_pricing_attestation(wrong_sig)

    # Tampered rate after signing
    valid = _sign_pricing(now=now)
    tampered_rate = valid.model_copy(update={"usd_per_1k_in": 0.00001})
    with pytest.raises(ValueError, match="Attestation signature verification failed"):
        guard.record_pricing_attestation(tampered_rate)

    # Valid attestation recorded, then SQLite attestation_json mutated out-of-band -> fails closed!
    guard.record_pricing_attestation(valid)
    tampered_json = valid.model_copy(update={"usd_per_1k_in": 0.0001}).model_dump_json()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE pricing_verifications SET usd_per_1k_in = 0.0001, attestation_json = ? "
            "WHERE provider = 'openrouter' AND model_id = 'openai/gpt-4o'",
            (tampered_json,),
        )
        conn.commit()
    assert guard.get_pricing_evidence_model("openrouter", "openai/gpt-4o") is None
    with pytest.raises(NeuroRouteError):
        await guard.check_and_reserve(
            "openrouter",
            "openai/gpt-4o",
            "paid",
            estimated_cost_usd=0.01,
            token_bound_kind="exact_provider_count",
        )


# ---------------------------------------------------------------------------
# 3. Future verified_at / effective_date and stale >max_age pricing rejected
# ---------------------------------------------------------------------------
def test_r4_03_rejects_future_and_too_old_pricing_attestations(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=tmp_path / "r4_03.db",
        pricing_trust_roots=_PRICING_ROOTS,
    )

    future_verified = _sign_pricing(
        now=now,
        verified_at=now + timedelta(minutes=5),
        effective_date=now,
        expires_at=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="future"):
        guard.record_pricing_attestation(future_verified, now=now)

    future_effective = _sign_pricing(
        now=now,
        verified_at=now,
        effective_date=now + timedelta(minutes=5),
        expires_at=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="future"):
        guard.record_pricing_attestation(future_effective, now=now)

    too_old = _sign_pricing(
        now=now,
        verified_at=now - timedelta(hours=25),
        effective_date=now - timedelta(hours=25),
        expires_at=now + timedelta(hours=2),
    )
    with pytest.raises(ValueError, match="maximum approved age"):
        guard.record_pricing_attestation(too_old, now=now)


# ---------------------------------------------------------------------------
# 4. Arbitrarily distant expires_at and expired pricing attestation rejected
# ---------------------------------------------------------------------------
def test_r4_04_rejects_expired_and_overlong_expiry_horizon_pricing(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=tmp_path / "r4_04.db",
        pricing_trust_roots=_PRICING_ROOTS,
    )

    expired = _sign_pricing(
        now=now,
        verified_at=now - timedelta(hours=2),
        effective_date=now - timedelta(hours=2),
        expires_at=now - timedelta(seconds=10),
    )
    with pytest.raises(ValueError, match="expired"):
        guard.record_pricing_attestation(expired, now=now)

    distant_expiry = _sign_pricing(
        now=now,
        verified_at=now,
        effective_date=now,
        expires_at=now + timedelta(days=3650),
    )
    with pytest.raises(ValueError, match="horizon"):
        guard.record_pricing_attestation(distant_expiry, now=now)


# ---------------------------------------------------------------------------
# 5. Missing component pricing (reasoning, image) blocks paid dispatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_05_blocks_missing_component_pricing_reasoning_and_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    now = datetime.now(UTC)
    http_calls = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    # Missing usd_per_1k_reasoning when max_reasoning_tokens > 0
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 1.0
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "r4_05_reason.db")
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].max_reasoning_tokens = 250
    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "c5r.db", enabled=False),
        pricing_trust_roots=_PRICING_ROOTS,
    )
    reg.record_pricing_attestation(
        _sign_pricing(
            provider="openrouter",
            model_id=cfg.models.tiers["S"].model_id,
            usd_per_1k_reasoning=None,
            now=now,
        )
    )
    reg.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(handler),
            spend_guard=reg.spend_guard,
        )
    )
    with pytest.raises(NeuroRouteError) as exc_r:
        await reg.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "think"}], max_tokens=50),
            strict_live=True,
        )
    assert exc_r.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0

    # Missing usd_per_image on image request
    cfg_img = load_config()
    cfg_img.provider_mode = "auto"
    cfg_img.policy.allow_paid_providers = True
    cfg_img.policy.max_actual_cost_usd = 1.0
    cfg_img.policy.shared_spend_ledger_path = str(tmp_path / "r4_05_img.db")
    cfg_img.models.tiers["S"].provider = "openrouter"
    cfg_img.models.tiers["S"].billing = "paid"
    cfg_img.models.tiers["S"].max_reasoning_tokens = 0
    reg_img = ProviderRegistry(
        cfg_img,
        cache=ResponseCache(tmp_path / "c5i.db", enabled=False),
        pricing_trust_roots=_PRICING_ROOTS,
    )
    reg_img.record_pricing_attestation(
        _sign_pricing(
            provider="openrouter",
            model_id=cfg_img.models.tiers["S"].model_id,
            usd_per_image=None,
            now=now,
        )
    )
    reg_img.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(handler),
            spend_guard=reg_img.spend_guard,
        )
    )
    with pytest.raises(NeuroRouteError) as exc_i:
        await reg_img.invoke(
            "S",
            GenerationRequest(
                messages=[{"role": "user", "content": "see"}],
                max_tokens=50,
                image_b64=_make_png_data_uri(),
            ),
            strict_live=True,
        )
    assert exc_i.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0


# ---------------------------------------------------------------------------
# 6. Heuristic estimates and unsupported input formats block paid dispatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_06_blocks_heuristic_estimates_and_unsupported_input_formats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    now = datetime.now(UTC)

    # Heuristic TokenBoundResult ("conservative_estimate") rejected by compute_max_request_cost_usd
    req = GenerationRequest(messages=[{"role": "user", "content": "hello"}], max_tokens=50)
    heuristic_res = estimate_conservative_input_tokens(req.messages, provider="openrouter")
    assert getattr(heuristic_res, "bound_kind", None) == "conservative_estimate"

    tier = ModelTierConfig(
        provider="openrouter",
        model_id="openai/gpt-4o",
        family="gpt",
        billing="paid",
        max_input_tokens=4096,
    )
    att = _sign_pricing(provider="openrouter", model_id="openai/gpt-4o", now=now)
    with pytest.raises(NeuroRouteError) as exc_est:
        compute_max_request_cost_usd(
            tier,
            req,
            pricing_evidence=att,
            pricing_trust_roots=_PRICING_ROOTS,
            token_count_result=heuristic_res,
        )
    assert exc_est.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # OpenRouter count_input_tokens returns None -> paid invoke blocked even with valid pricing
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 1.0
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "r4_06.db")
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].max_reasoning_tokens = 0
    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "c6.db", enabled=False),
        pricing_trust_roots=_PRICING_ROOTS,
    )
    reg.record_pricing_attestation(
        _sign_pricing(provider="openrouter", model_id=cfg.models.tiers["S"].model_id, now=now)
    )
    http_calls = {"n": 0}
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(
            lambda _r: http_calls.__setitem__("n", http_calls["n"] + 1)
            or httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        ),
        spend_guard=reg.spend_guard,
    )
    with pytest.raises(NeuroRouteError) as exc_or:
        await reg.invoke("S", req, strict_live=True)
    assert exc_or.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0

    # Unsupported formats fail closed in estimate_conservative_input_tokens
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [{"role": "user", "content": [{"type": "audio_input", "data": "AA"}]}],
            provider="openrouter",
        )
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                    ],
                }
            ],
            provider="openrouter",
        )
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [{"role": "user", "content": "hi"}],
            provider="gemini",
            tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
        )


# ---------------------------------------------------------------------------
# 7. Unbounded paid images blocked + Gemini :countTokens works when exact
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_07_blocks_unbounded_paid_images_and_verifies_gemini_count_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    img_uri = _make_png_data_uri()
    now = datetime.now(UTC)

    # Heuristic image request has image_tokens_bounded=False (no 765 constant bound!)
    est_img = estimate_conservative_input_tokens(
        [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": img_uri}}],
            }
        ],
        provider="openrouter",
    )
    assert getattr(est_img, "image_tokens_bounded", True) is False

    # OpenRouter paid image with un-bounded count_input_tokens blocked
    token_cls = _require_attr(base_mod, "TokenBoundResult")
    digest_fn = _require_attr(base_mod, "compute_request_digest")
    tier = ModelTierConfig(
        provider="openrouter",
        model_id="openai/gpt-4o",
        family="gpt",
        billing="paid",
        max_input_tokens=4096,
    )
    req_img = GenerationRequest(
        messages=[{"role": "user", "content": "describe"}],
        max_tokens=50,
        image_b64=img_uri,
    )
    att = _sign_pricing(
        provider="openrouter", model_id="openai/gpt-4o", usd_per_image=0.01, now=now
    )
    unbounded_tb = token_cls(
        tokens=100,
        bound_kind="exact_provider_count",
        provider="openrouter",
        model_id="openai/gpt-4o",
        request_digest_sha256=digest_fn(
            "openrouter", "openai/gpt-4o", req_img.messages, image_b64=img_uri
        ),
        image_count=1,
        image_tokens_bounded=False,
    )
    with pytest.raises(NeuroRouteError) as exc_unb:
        compute_max_request_cost_usd(
            tier,
            req_img,
            pricing_evidence=att,
            pricing_trust_roots=_PRICING_ROOTS,
            token_count_result=unbounded_tb,
        )
    assert exc_unb.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # GeminiProvider.count_input_tokens uses :countTokens API for exact count
    seen_urls: list[str] = []

    def gem_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url).endswith(":countTokens"):
            return httpx.Response(200, json={"totalTokens": 32})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gem ok"}]}}],
                "usageMetadata": {"promptTokenCount": 32, "candidatesTokenCount": 4},
            },
        )

    gem_prov = GeminiProvider(
        api_key="gem-test-key",
        transport=httpx.MockTransport(gem_handler),
    )
    cnt_res = await gem_prov.count_input_tokens(
        GenerationRequest(
            messages=[{"role": "user", "content": "hello"}],
            model_id="gemini-2.5-flash",
            max_tokens=20,
        )
    )
    assert cnt_res is not None
    assert cnt_res.bound_kind == "exact_provider_count"
    assert cnt_res.tokens == 32
    assert any(u.endswith(":countTokens") for u in seen_urls)

    # If :countTokens fails with 500, GeminiProvider.count_input_tokens returns None (fails closed)
    gem_err = GeminiProvider(
        api_key="gem-test-key",
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="err")),
    )
    assert (
        await gem_err.count_input_tokens(
            GenerationRequest(
                messages=[{"role": "user", "content": "hello"}],
                model_id="gemini-2.5-flash",
                max_tokens=20,
            )
        )
        is None
    )


# ---------------------------------------------------------------------------
# 8. Shared SQLite ledger authority & conflicting ledger_id isolation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_08_ledger_authority_and_conflicting_ledger_id_isolation(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    auth_db = tmp_path / "auth_spend.db"
    other_db = tmp_path / "other_spend.db"
    att = _sign_pricing(now=now)

    g1 = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=auth_db,
        authoritative_spend_ledger_path=auth_db,
        execution_topology="multi_process_single_host",
        host_id="host-alpha",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    g1.record_pricing_attestation(att)
    expected_id = g1.ledger_id

    g2 = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=auth_db,
        authoritative_spend_ledger_path=auth_db,
        expected_ledger_id=expected_id,
        execution_topology="multi_process_single_host",
        host_id="host-alpha",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    g1._check_shared_ledger_guaranteed()
    g2._check_shared_ledger_guaranteed()
    assert g2.ledger_id == expected_id
    with pytest.raises(NeuroRouteError, match="paid_dispatch_not_supported"):
        await g1.check_and_reserve(
            "openrouter",
            "openai/gpt-4o",
            "paid",
            estimated_cost_usd=0.03,
            token_bound_kind="exact_provider_count",
        )
    _seed_test_reservation(auth_db, "res_r4_08_1", "openrouter", "openai/gpt-4o", 0.03)
    await g1.mark_dispatched("res_r4_08_1")
    await g1.reconcile("res_r4_08_1", 0.03)
    assert g2.spent_usd == pytest.approx(0.03)

    # Distinct DB path cannot impersonate authoritative ledger or expected_ledger_id
    rogue_path = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=other_db,
        authoritative_spend_ledger_path=auth_db,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    rogue_path.record_pricing_attestation(att)
    with pytest.raises(NeuroRouteError, match="authoritative"):
        rogue_path._check_shared_ledger_guaranteed()

    rogue_id = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=other_db,
        expected_ledger_id=expected_id,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    rogue_id.record_pricing_attestation(att)
    with pytest.raises(NeuroRouteError, match="conflicting ledger identity"):
        rogue_id._check_shared_ledger_guaranteed()


# ---------------------------------------------------------------------------
# 9. Multi-host topology and cross-host SQLite access blocked
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_09_blocks_multi_host_topology_and_host_mismatch(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    att = _sign_pricing(now=now)
    db_mh = tmp_path / "mh.db"

    g_mh = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_mh,
        execution_topology="multi_host",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    g_mh.record_pricing_attestation(att)
    with pytest.raises(NeuroRouteError, match="multi_host"):
        g_mh._check_shared_ledger_guaranteed()

    # Host binding: ledger initialized by host-A blocks host-B accessing same SQLite DB
    db_hb = tmp_path / "host_bind.db"
    g_host_a = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_hb,
        execution_topology="multi_process_single_host",
        host_id="host-A",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    g_host_a.record_pricing_attestation(att)
    g_host_b = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_hb,
        execution_topology="multi_process_single_host",
        host_id="host-B",
        pricing_trust_roots=_PRICING_ROOTS,
    )
    with pytest.raises(NeuroRouteError, match="cross-host access"):
        g_host_b._check_shared_ledger_guaranteed()


# ---------------------------------------------------------------------------
# 10. Missing explicit spend_ledger_path blocks paid dispatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_10_blocks_missing_explicit_spend_ledger_path(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=None,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    guard.record_pricing_attestation(_sign_pricing(now=now))
    with pytest.raises(NeuroRouteError, match="spend_ledger_path"):
        guard._check_shared_ledger_guaranteed()
    with pytest.raises(NeuroRouteError, match="paid_dispatch_not_supported"):
        await guard.check_and_reserve(
            "openrouter",
            "openai/gpt-4o",
            "paid",
            estimated_cost_usd=0.01,
            token_bound_kind="exact_provider_count",
        )


# ---------------------------------------------------------------------------
# 11. Free TPM: minute rollover, cross-process, unbounded images, reconcile, stream
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_11_free_tpm_rollover_cross_process_unbounded_images_and_reconcile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    t0 = datetime(2026, 6, 1, 12, 0, 10, tzinfo=UTC)
    tpm_db = tmp_path / "r4_11_tpm.db"
    guard = PaidSpendGuard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=tpm_db,
    )
    guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id="free-tpm-m",
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=1),
            free_rpm_limit=100,
            free_tpm_limit=500,
        )
    )

    # Minute rollover: 300 ok at t0, second 300 fails at t0+5s, succeeds at t0+61s
    await guard.check_and_consume_free_quota(
        "openrouter", "free-tpm-m", rpm_limit=100, tpm_limit=500, estimated_tokens=300, now=t0
    )
    with pytest.raises(NeuroRouteError) as exc_win:
        await guard.check_and_consume_free_quota(
            "openrouter",
            "free-tpm-m",
            rpm_limit=100,
            tpm_limit=500,
            estimated_tokens=300,
            now=t0 + timedelta(seconds=5),
        )
    assert exc_win.value.code == ErrorCode.RATE_LIMITED
    await guard.check_and_consume_free_quota(
        "openrouter",
        "free-tpm-m",
        rpm_limit=100,
        tpm_limit=500,
        estimated_tokens=300,
        now=t0 + timedelta(seconds=61),
    )

    # Positive actual-token overage reconciliation counts toward remaining minute budget
    t1 = t0 + timedelta(minutes=2)
    await guard.check_and_consume_free_quota(
        "openrouter", "free-tpm-m", rpm_limit=100, tpm_limit=500, estimated_tokens=150, now=t1
    )
    await guard.reconcile_free_actual_tokens(
        "openrouter", "free-tpm-m", reserved_tokens=150, actual_tokens=450, now=t1
    )
    # 450 consumed in minute t1 -> another 100 tokens exceeds 500 -> rate limited!
    with pytest.raises(NeuroRouteError) as exc_ov:
        await guard.check_and_consume_free_quota(
            "openrouter",
            "free-tpm-m",
            rpm_limit=100,
            tpm_limit=500,
            estimated_tokens=100,
            now=t1 + timedelta(seconds=2),
        )
    assert exc_ov.value.code == ErrorCode.RATE_LIMITED

    # Unbounded image on free TPM-capped model fails closed (both direct guard & streaming)
    with pytest.raises(NeuroRouteError) as exc_img_free:
        await guard.check_and_consume_free_quota(
            "openrouter",
            "free-tpm-m",
            rpm_limit=100,
            tpm_limit=500,
            estimated_tokens=100,
            has_unbounded_images=True,
            now=t1 + timedelta(minutes=2),
        )
    assert exc_img_free.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    sse_ok = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
    prov = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=sse_ok)),
        spend_guard=guard,
    )
    with pytest.raises(NeuroRouteError) as exc_stream_img:
        _ = [
            c
            async for c in prov.stream_generate(
                GenerationRequest(
                    model_id="free-tpm-m",
                    billing="free",
                    messages=[{"role": "user", "content": "describe"}],
                    max_tokens=20,
                    image_b64=_make_png_data_uri(),
                )
            )
        ]
    assert exc_stream_img.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # Stream includes max_reasoning_tokens in free TPM reservation + retains on cancellation
    req_reason_free = GenerationRequest(
        model_id="free-tpm-m",
        billing="free",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=100,
        max_reasoning_tokens=300,
    )
    gen = prov.stream_generate(req_reason_free)
    assert await anext(gen) == "ok"
    await gen.aclose()
    with pytest.raises(NeuroRouteError) as exc_reason_2:
        _ = [c async for c in prov.stream_generate(req_reason_free)]
    assert exc_reason_2.value.code == ErrorCode.RATE_LIMITED

    # Cross-process atomic enforcement on fresh minute window
    guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="groq",
            model_id="free-mp-tpm",
            verified_billing="free",
            source="groq_account_probe",
            verified_at=datetime.now(UTC),
            expires_at=datetime.now(UTC) + timedelta(hours=1),
            free_rpm_limit=100,
            free_tpm_limit=400,
        )
    )
    backend_dir = str(Path(__file__).resolve().parents[1])
    worker = """
import asyncio, os, pathlib
from neuroroute.providers.base import PaidSpendGuard
from neuroroute.core.schemas import NeuroRouteError

guard = PaidSpendGuard(spend_ledger_path=pathlib.Path(os.environ['TPM_DB']))
async def main():
    ok = 0
    for _ in range(2):
        try:
            await guard.check_and_consume_free_quota(
                'groq', 'free-mp-tpm', rpm_limit=100, tpm_limit=400, estimated_tokens=250
            )
            ok += 1
        except NeuroRouteError:
            pass
    print(f'OK={ok}')
asyncio.run(main())
"""
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker],
            env={**os.environ, "PYTHONPATH": backend_dir, "TPM_DB": str(tpm_db)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    total_ok = 0
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, err
        for ln in out.splitlines():
            if ln.startswith("OK="):
                total_ok += int(ln.split("=", 1)[1])
    assert total_ok == 1
    assert compute_upper_bound_input_tokens([{"role": "user", "content": "hi"}]) > 0


# ---------------------------------------------------------------------------
# 12. Real subprocess kill() crash recovery (before and after mark_dispatched)
# ---------------------------------------------------------------------------
def test_r4_12_real_subprocess_sigkill_crash_recovery(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    db_path = tmp_path / "r4_12_crash.db"
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_path,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    guard.record_pricing_attestation(_sign_pricing(now=now))
    backend_dir = str(Path(__file__).resolve().parents[1])
    base_env = {**os.environ, "PYTHONPATH": backend_dir, "CRASH_DB": str(db_path)}

    # Case A: killed BEFORE mark_dispatched -> recovery releases exposure cleanly
    script_before = """
import asyncio, os, pathlib, sqlite3
from datetime import UTC, datetime
from neuroroute.providers.base import PaidSpendGuard

db_p = pathlib.Path(os.environ['CRASH_DB'])
guard = PaidSpendGuard(
    allow_paid_providers=True,
    max_actual_cost_usd=1.0,
    spend_ledger_path=db_p,
    pricing_trust_roots={'r4-pricing-k1': b'r4-pricing-hmac-secret-test-key-01'},
)
async def main():
    res_id = 'res_sigkill_before_1'
    ts = datetime.now(UTC).isoformat()
    with sqlite3.connect(str(db_p)) as conn:
        conn.execute("UPDATE ledger_state SET reserved_usd = reserved_usd + 0.025 WHERE id = 1")
        conn.execute(
            "INSERT INTO reservations VALUES (?, 'openrouter', 'openai/gpt-4o', 'paid', "
            "0.025, NULL, 0, 'reserved', ?, ?)",
            (res_id, ts, ts),
        )
        conn.commit()
    print(f'READY:{res_id}', flush=True)
    await asyncio.sleep(30)
asyncio.run(main())
"""
    p_before = subprocess.Popen(
        [sys.executable, "-c", script_before],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p_before.stdout is not None
    line_before = p_before.stdout.readline().strip()
    if not line_before.startswith("READY:"):
        err_out = p_before.stderr.read() if p_before.stderr else ""
        p_before.kill()
        p_before.wait(timeout=10)
        pytest.fail(f"unexpected output: {line_before!r}, stderr={err_out!r}")
    res_before_id = line_before.split(":", 1)[1]
    p_before.kill()
    p_before.wait(timeout=10)

    recover_before = """
import asyncio, json, os, pathlib
from neuroroute.providers.base import PaidSpendGuard

guard = PaidSpendGuard(
    allow_paid_providers=True,
    max_actual_cost_usd=1.0,
    spend_ledger_path=pathlib.Path(os.environ['CRASH_DB']),
    pricing_trust_roots={'r4-pricing-k1': b'r4-pricing-hmac-secret-test-key-01'},
)
async def main():
    released = await guard.recover_never_dispatched_reservations()
    print(json.dumps({
        'released': released,
        'reserved': guard.reserved_usd,
        'spent': guard.spent_usd,
    }))
asyncio.run(main())
"""
    out_rb = subprocess.check_output(
        [sys.executable, "-c", recover_before], env=base_env, text=True, timeout=20
    )
    data_rb = json.loads(out_rb.strip().splitlines()[-1])
    assert data_rb["released"] == [res_before_id]
    assert data_rb["reserved"] == pytest.approx(0.0)
    assert data_rb["spent"] == pytest.approx(0.0)

    # Case B: killed AFTER mark_dispatched -> recovery preserves reserved exposure until worst-case
    script_after = """
import asyncio, os, pathlib, sqlite3
from datetime import UTC, datetime
from neuroroute.providers.base import PaidSpendGuard

db_p = pathlib.Path(os.environ['CRASH_DB'])
guard = PaidSpendGuard(
    allow_paid_providers=True,
    max_actual_cost_usd=1.0,
    spend_ledger_path=db_p,
    pricing_trust_roots={'r4-pricing-k1': b'r4-pricing-hmac-secret-test-key-01'},
)
async def main():
    res_id = 'res_sigkill_after_1'
    ts = datetime.now(UTC).isoformat()
    with sqlite3.connect(str(db_p)) as conn:
        conn.execute("UPDATE ledger_state SET reserved_usd = reserved_usd + 0.04 WHERE id = 1")
        conn.execute(
            "INSERT INTO reservations VALUES (?, 'openrouter', 'openai/gpt-4o', 'paid', "
            "0.04, NULL, 0, 'reserved', ?, ?)",
            (res_id, ts, ts),
        )
        conn.commit()
    await guard.mark_dispatched(res_id)
    print(f'DISPATCHED:{res_id}', flush=True)
    await asyncio.sleep(30)
asyncio.run(main())
"""
    p_after = subprocess.Popen(
        [sys.executable, "-c", script_after],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p_after.stdout is not None
    line_after = p_after.stdout.readline().strip()
    if not line_after.startswith("DISPATCHED:"):
        err_out = p_after.stderr.read() if p_after.stderr else ""
        p_after.kill()
        p_after.wait(timeout=10)
        pytest.fail(f"unexpected output: {line_after!r}, stderr={err_out!r}")
    res_after_id = line_after.split(":", 1)[1]
    p_after.kill()
    p_after.wait(timeout=10)

    recover_after = f"""
import asyncio, json, os, pathlib
from neuroroute.providers.base import PaidSpendGuard

guard = PaidSpendGuard(
    allow_paid_providers=True,
    max_actual_cost_usd=1.0,
    spend_ledger_path=pathlib.Path(os.environ['CRASH_DB']),
    pricing_trust_roots={{'r4-pricing-k1': b'r4-pricing-hmac-secret-test-key-01'}},
)
async def main():
    released = await guard.recover_never_dispatched_reservations()
    preserved_reserved = guard.reserved_usd
    settled = await guard.reconcile_dispatched_reservation(
        {res_after_id!r}, assume_worst_case=True
    )
    print(json.dumps({{
        'released': released,
        'preserved_reserved': preserved_reserved,
        'settled': settled,
        'final_reserved': guard.reserved_usd,
        'final_spent': guard.spent_usd,
    }}))
asyncio.run(main())
"""
    out_ra = subprocess.check_output(
        [sys.executable, "-c", recover_after], env=base_env, text=True, timeout=20
    )
    data_ra = json.loads(out_ra.strip().splitlines()[-1])
    assert data_ra["released"] == []
    assert data_ra["preserved_reserved"] == pytest.approx(0.04)
    assert data_ra["settled"] == pytest.approx(0.04)
    assert data_ra["final_reserved"] == pytest.approx(0.0)
    assert data_ra["final_spent"] == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# 13. Duplicate reservation settlement and unknown reservation_id rejected
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_13_rejects_duplicate_and_unknown_reservation_settlement(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    db_path = tmp_path / "r4_13.db"
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db_path,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    guard.record_pricing_attestation(_sign_pricing(now=now))
    with pytest.raises(NeuroRouteError, match="paid_dispatch_not_supported"):
        await guard.check_and_reserve(
            "openrouter",
            "openai/gpt-4o",
            "paid",
            estimated_cost_usd=0.02,
            token_bound_kind="exact_provider_count",
        )
    res_id = "res_r4_13_dup"
    _seed_test_reservation(db_path, res_id, "openrouter", "openai/gpt-4o", 0.02)
    await guard.mark_dispatched(res_id)
    await guard.reconcile(res_id, 0.01)

    with pytest.raises(NeuroRouteError):
        await guard.reconcile(res_id, 0.01)
    with pytest.raises(NeuroRouteError):
        await guard.reconcile_dispatched_reservation(res_id, assume_worst_case=True)
    with pytest.raises(NeuroRouteError):
        await guard.reconcile("res_does_not_exist_1234", 0.01)


# ---------------------------------------------------------------------------
# 14. Unsigned GenerationCapabilityEvidence & tampered SignedCapabilityAttestation rejected
# ---------------------------------------------------------------------------
def test_r4_14_rejects_unsigned_and_tampered_capability_evidence(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    db_path = tmp_path / "r4_14.db"
    guard = _make_guard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=db_path,
        capability_trust_roots=_CAP_ROOTS,
    )

    with pytest.raises(ValueError, match="Unsigned GenerationCapabilityEvidence"):
        guard.record_generation_capability(
            GenerationCapabilityEvidence(
                provider="openrouter",
                model_id="meta-llama/llama-3.2-3b-instruct:free",
                capable=True,
                status="verified",
                source="safe_generation_probe",
                verified_at=now,
                expires_at=now + timedelta(minutes=10),
                reason="ok",
            )
        )

    untrusted_cap = _sign_cap(now=now, key_id="bad-cap-k", secret_key=b"other")
    with pytest.raises(ValueError, match="Untrusted attestation key_id"):
        guard.record_generation_capability_attestation(untrusted_cap)

    valid_cap = _sign_cap(now=now)
    tampered_cap = valid_cap.model_copy(update={"model_id": "different/model"})
    with pytest.raises(ValueError, match="Attestation signature verification failed"):
        guard.record_generation_capability_attestation(tampered_cap)

    # Valid record persisted, then SQLite attestation_json mutated -> unverified
    guard.record_generation_capability_attestation(valid_cap)
    tampered_cap_json = valid_cap.model_copy(update={"capable": False}).model_dump_json()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE generation_capabilities SET capable = 0, attestation_json = ? "
            "WHERE provider = 'openrouter' AND model_id = 'meta-llama/llama-3.2-3b-instruct:free'",
            (tampered_cap_json,),
        )
        conn.commit()
    cap_res = guard.get_generation_capability(
        "openrouter", "meta-llama/llama-3.2-3b-instruct:free"
    )
    assert cap_res["verified"] is False
    assert cap_res["status"] == "unverified"


# ---------------------------------------------------------------------------
# 15. Future, stale (>max_age), expired, and >max_horizon capability rejected
# ---------------------------------------------------------------------------
def test_r4_15_rejects_future_stale_expired_and_overlong_capability_attestations(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    guard = PaidSpendGuard(
        allow_paid_providers=False,
        max_actual_cost_usd=0.0,
        spend_ledger_path=tmp_path / "r4_15.db",
        capability_trust_roots=_CAP_ROOTS,
    )

    with pytest.raises(ValueError, match="future"):
        guard.record_generation_capability_attestation(
            _sign_cap(
                now=now,
                verified_at=now + timedelta(minutes=5),
                expires_at=now + timedelta(minutes=30),
            ),
            now=now,
        )
    with pytest.raises(ValueError, match="maximum approved age"):
        guard.record_generation_capability_attestation(
            _sign_cap(
                now=now,
                verified_at=now - timedelta(hours=2),
                expires_at=now + timedelta(minutes=30),
            ),
            now=now,
        )
    with pytest.raises(ValueError, match="expired"):
        guard.record_generation_capability_attestation(
            _sign_cap(
                now=now,
                verified_at=now - timedelta(minutes=20),
                expires_at=now - timedelta(seconds=10),
            ),
            now=now,
        )
    with pytest.raises(ValueError, match="horizon"):
        guard.record_generation_capability_attestation(
            _sign_cap(
                now=now,
                verified_at=now,
                expires_at=now + timedelta(hours=48),
            ),
            now=now,
        )


# ---------------------------------------------------------------------------
# 16. list_models + billing verified NEVER satisfies generation capability or operational
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_16_list_models_plus_billing_never_marks_operational_or_capable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "r4_16.db")
    cfg.models.tiers["L"].provider = "openrouter"
    cfg.models.tiers["L"].model_id = "qwen/qwen-2.5-72b-instruct:free"
    cfg.models.tiers["L"].family = "qwen2.5"
    cfg.models.tiers["L"].billing = "free"
    cfg.models.tiers["V"].provider = "openrouter"
    cfg.models.tiers["V"].model_id = "meta-llama/llama-3.2-3b-instruct:free"
    cfg.models.tiers["V"].family = "llama3.2"
    cfg.models.tiers["V"].billing = "free"

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    reg = _make_registry(
        cfg,
        cache=ResponseCache(tmp_path / "c16.db", enabled=False),
        capability_trust_roots=_CAP_ROOTS,
    )

    def or_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/models/user") or path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "qwen/qwen-2.5-72b-instruct:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                        },
                        {
                            "id": "meta-llama/llama-3.2-3b-instruct:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                        },
                    ]
                },
            )
        if path.endswith("/key"):
            return httpx.Response(
                200,
                json={"data": {"is_free_tier": True, "limit": 0, "limit_remaining": 0}},
            )
        return httpx.Response(404, json={})

    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(or_handler),
        spend_guard=reg.spend_guard,
    )
    now = datetime.now(UTC)
    for tier_key in ("L", "V"):
        reg.record_billing_verification(
            BillingVerificationEvidence(
                provider="openrouter",
                model_id=cfg.models.tiers[tier_key].model_id,
                verified_billing="free",
                source="openrouter_models_api",
                verified_at=now,
                expires_at=now + timedelta(hours=1),
            )
        )

    health = await reg.health_models(query_live=True)
    vs = health["verifier_status"]
    assert vs["account_model_list_accessible"] is True
    assert vs["billing_verified"] is True
    assert vs["generation_capability_verified"] is False
    assert vs["generation_capability_status"] == "unverified"
    assert vs["operational_available"] is False
    assert health["independent_verifier_available"] is False


# ---------------------------------------------------------------------------
# 17. Mock/live separation, restart budget persistence, concurrent budget cap
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_r4_17_mock_live_separation_restart_persistence_and_concurrent_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    now = datetime.now(UTC)

    # A. Mock mode sets simulated_verifier_available=True while independent_verifier_available=False
    cfg_mock = load_config()
    cfg_mock.provider_mode = "mock"
    cfg_mock.policy.shared_spend_ledger_path = str(tmp_path / "r4_17_mock.db")
    reg_mock = ProviderRegistry(
        cfg_mock,
        cache=ResponseCache(tmp_path / "c17m.db", enabled=False),
    )
    hm_mock = await reg_mock.health_models()
    assert hm_mock["simulated_verifier_available"] is True
    assert hm_mock["independent_verifier_available"] is False
    assert hm_mock["verifier_status"]["operational_available"] is False

    # B. SQLite budget persists across process/guard restarts & enforces exact concurrent cap
    db_persist = tmp_path / "r4_17_budget.db"
    g_boot = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=db_persist,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    g_boot.record_pricing_attestation(_sign_pricing(now=now))
    _seed_test_reservation(db_persist, "res_r4_17_1", "openrouter", "openai/gpt-4o", 0.02)
    await g_boot.mark_dispatched("res_r4_17_1")
    await g_boot.reconcile("res_r4_17_1", 0.02)

    # Fresh guard simulating restart sees $0.02 spent; paid stays blocked while free quota enforces
    g_restart = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=db_persist,
        pricing_trust_roots=_PRICING_ROOTS,
    )
    assert g_restart.spent_usd == pytest.approx(0.02)

    with pytest.raises(NeuroRouteError, match="paid_dispatch_not_supported"):
        await g_restart.check_and_reserve(
            "openrouter",
            "openai/gpt-4o",
            "paid",
            estimated_cost_usd=0.015,
            token_bound_kind="exact_provider_count",
        )

    async def _try_free() -> bool:
        try:
            await g_restart.check_and_consume_free_quota(
                "openrouter",
                "free-concurrent-m",
                rpm_limit=10,
                tpm_limit=400,
                estimated_tokens=150,
                now=now,
            )
            return True
        except NeuroRouteError:
            return False

    results = await asyncio.gather(*[_try_free() for _ in range(5)])
    # TPM=400 / 150 tokens -> strictly 2 succeed out of 5 concurrent tasks
    assert sum(1 for ok in results if ok) == 2

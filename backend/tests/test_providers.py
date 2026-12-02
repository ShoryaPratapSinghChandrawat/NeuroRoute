"""Tests for MockProvider determinism, rate limiter, cache, ledger, spend guard, and health."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, MockScenarioContext, NeuroRouteError
from neuroroute.providers.base import (
    GenerationRequest,
    PaidSpendGuard,
    ProviderCallLedger,
    SignedPricingAttestation,
    TokenBoundResult,
    compute_request_digest,
    compute_upper_bound_input_tokens,
    issue_signed_pricing_attestation,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.ratelimit import TokenBucketRateLimiter
from neuroroute.providers.registry import ProviderRegistry
from PIL import Image

_TEST_PRICING_KEY_ID = "test-pricing-k1"
_TEST_PRICING_SECRET = b"test-pricing-secret-value-round4"
_TEST_PRICING_ROOTS: dict[str, bytes] = {_TEST_PRICING_KEY_ID: _TEST_PRICING_SECRET}


def _sign_test_pricing(
    *,
    provider: str,
    model_id: str,
    usd_per_1k_in: float = 0.01,
    usd_per_1k_out: float = 0.02,
    usd_per_1k_reasoning: float | None = None,
    usd_per_image: float | None = None,
    max_input_tokens: int = 4096,
    now: datetime | None = None,
) -> SignedPricingAttestation:
    ts = now or datetime.now(UTC)
    return issue_signed_pricing_attestation(
        attestation_id=f"att_{provider}_{model_id}_{int(ts.timestamp())}",
        key_id=_TEST_PRICING_KEY_ID,
        secret_key=_TEST_PRICING_SECRET,
        provider=provider,
        model_id=model_id,
        usd_per_1k_in=usd_per_1k_in,
        usd_per_1k_out=usd_per_1k_out,
        usd_per_1k_reasoning=usd_per_1k_reasoning,
        usd_per_image=usd_per_image,
        max_input_tokens=max_input_tokens,
        source_artifact_id="test_pricing_snapshot",
        source_digest_sha256="a" * 64,
        verified_at=ts,
        effective_date=ts,
        expires_at=ts + timedelta(hours=1),
    )


def _attach_exact_mock_counter(
    provider: Any,
    *,
    tokens: int | None = None,
    image_bounded: bool = True,
) -> Any:
    async def _count_input_tokens(
        req: GenerationRequest, model_id: str | None = None
    ) -> TokenBoundResult:
        resolved_model = model_id or req.model_id or ""
        digest = compute_request_digest(
            provider.name,
            resolved_model,
            req.messages,
            tools=req.tools,
            tool_choice=req.tool_choice,
            image_b64=req.image_b64,
        )
        base_tokens = (
            tokens
            if tokens is not None
            else compute_upper_bound_input_tokens(
                req.messages,
                model_id=resolved_model,
                provider=provider.name,
                tools=req.tools,
                tool_choice=req.tool_choice,
            )
        )
        return TokenBoundResult(
            tokens=base_tokens,
            bound_kind="exact_provider_count",
            provider=provider.name,
            model_id=resolved_model,
            request_digest_sha256=digest,
            image_count=1 if req.image_b64 else 0,
            image_tokens_bounded=image_bounded if req.image_b64 else False,
            estimation_mode="exact_provider_count",
        )

    provider.count_input_tokens = _count_input_tokens
    return provider


@pytest.mark.asyncio
async def test_mock_provider_determinism() -> None:
    mock = MockProvider(default_seed=123)
    req = GenerationRequest(
        messages=[{"role": "user", "content": "What is the capital of Japan?"}],
        tier="S",
        model_id="mock-small-v1",
        family="mock_gen",
        billing="free",
        scenario_context=MockScenarioContext(seed=123, difficulty=0.2, gold_answer="Tokyo"),
    )
    r1 = await mock.generate(req)
    r2 = await mock.generate(req)
    assert r1.text == r2.text
    assert r1.tokens_in == r2.tokens_in
    assert r1.tokens_out == r2.tokens_out
    assert r1.original_inference_latency_ms == r2.original_inference_latency_ms


@pytest.mark.asyncio
async def test_rate_limiter_spacing() -> None:
    # 600 RPM = 10 req/sec, capacity=1 -> second call waits ~0.1s
    limiter = TokenBucketRateLimiter(rpm=600, capacity=1.0)
    await limiter.acquire()
    t0 = time.monotonic()
    waited = await limiter.acquire()
    elapsed = time.monotonic() - t0
    assert waited >= 0.05
    assert elapsed >= 0.05


def test_cache_replays_original_latency_and_isolates_namespaces(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.db", enabled=True)
    msgs = [{"role": "user", "content": "Hello"}]
    params = {"temperature": 0.2, "max_tokens": 100}

    cache.put(
        "mock",
        "mock-small-v1",
        msgs,
        params,
        namespace="ns_a",
        resolved_model_family="mock_gen",
        billing="free",
        text="Hi!",
        tokens_in=10,
        tokens_out=5,
        original_inference_latency_ms=142.5,
        cost_units=0.0025,
    )

    hit, lookup_ms = cache.get("mock", "mock-small-v1", msgs, params, namespace="ns_a")
    assert hit is not None
    assert hit["original_inference_latency_ms"] == 142.5
    assert hit["text"] == "Hi!"
    assert lookup_ms >= 0.0

    # Different namespace must miss
    miss, _ = cache.get("mock", "mock-small-v1", msgs, params, namespace="ns_b")
    assert miss is None


@pytest.mark.asyncio
async def test_atomic_ledger_parallel_cap_and_accounting() -> None:
    ledger = ProviderCallLedger(max_calls=5)

    async def worker(idx: int) -> bool:
        try:
            await ledger.reserve_call(
                "groq",
                is_retry=(idx % 2 == 0),
                is_fallback=(idx % 3 == 0),
            )
            return True
        except NeuroRouteError as exc:
            assert exc.code == ErrorCode.BUDGET_EXHAUSTED
            return False

    results = await asyncio.gather(*(worker(i) for i in range(12)))
    assert sum(results) == 5
    assert ledger.total_calls == 5
    snap = ledger.snapshot()
    assert snap["groq"].requests == 5


@pytest.mark.asyncio
async def test_paid_spend_guard_blocks_unknown_and_paid_allows_mock() -> None:
    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import BillingVerificationEvidence

    guard = PaidSpendGuard(allow_paid_providers=False, max_actual_cost_usd=0.0)

    # Mock is always allowed
    assert (await guard.check_and_reserve("mock", "mock-small-v1", "free")).reserved_usd == 0.0
    assert (await guard.check_and_reserve("mock", "mock-small-v1", "unknown")).reserved_usd == 0.0

    # Live free WITHOUT independent verification must be blocked
    with pytest.raises(NeuroRouteError) as exc_unver_free:
        await guard.check_and_reserve("groq", "llama-3.1-8b-instant", "free")
    assert exc_unver_free.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # Live free WITH fresh independent verification is allowed
    now = datetime.now(UTC)
    guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="groq",
            model_id="llama-3.1-8b-instant",
            verified_billing="free",
            source="groq_account_probe",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    assert (
        await guard.check_and_reserve("groq", "llama-3.1-8b-instant", "free")
    ).reserved_usd == 0.0

    # Live unknown or paid is blocked
    with pytest.raises(NeuroRouteError) as exc_u:
        await guard.check_and_reserve("groq", "llama-3.1-8b-instant", "unknown")
    assert exc_u.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    with pytest.raises(NeuroRouteError) as exc_p:
        await guard.check_and_reserve("gemini", "gemini-2.0-flash", "paid")
    assert exc_p.value.code == ErrorCode.PAID_PROVIDER_BLOCKED


@pytest.mark.asyncio
async def test_health_models_output_shape() -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    info = await reg.health_models(query_live=False)
    assert "providers" in info
    assert "models" in info
    assert "warnings" in info
    assert info["mock_active"] is True
    assert len(info["models"]) >= 4
    # All default live models have billing=unknown -> warnings present
    assert any("billing=unknown" in w for w in info["warnings"])


@pytest.mark.asyncio
async def test_gemini_uses_header_auth_never_leaks_key_in_url_or_errors() -> None:
    seen_urls: list[str] = []
    seen_headers: list[str] = []
    seen_mimes: list[str] = []
    secret = "AIzaTestSecretNeverLeak1234567890"

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append(request.headers.get("x-goog-api-key", ""))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash"}]})
        if request.url.path.endswith(":generateContent"):
            body = json.loads(request.content.decode("utf-8"))
            for c in body.get("contents", []):
                for p in c.get("parts", []):
                    if "inline_data" in p:
                        seen_mimes.append(p["inline_data"]["mime_type"])
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "JPEG chart ok"}]}}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
                },
            )
        return httpx.Response(404)

    prov = GeminiProvider(api_key=secret, transport=httpx.MockTransport(handler))
    mods = await prov.list_models()
    assert mods == ["gemini-2.5-flash"]

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color="red").save(buf, format="JPEG")
    jpg_data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    res = await prov.generate(
        GenerationRequest(
            messages=[{"role": "user", "content": "Read image"}],
            tier="VIS",
            model_id="gemini-2.5-flash",
            family="gemini",
            billing="free",
            image_b64=jpg_data_uri,
        )
    )
    assert res.text == "JPEG chart ok"
    assert seen_mimes == ["image/jpeg"]
    assert all(secret not in u and "key=" not in u for u in seen_urls)
    assert all(h == secret for h in seen_headers)

    # Error responses must never leak API key
    prov_err = GeminiProvider(
        api_key=secret, transport=httpx.MockTransport(lambda _: httpx.Response(401, text="denied"))
    )
    with pytest.raises(NeuroRouteError) as exc:
        await prov_err.list_models()
    assert secret not in str(exc.value)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_registry_retries_reserve_ledger_and_enforce_max_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "free"

    attempts = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
        )

    # Cap of 1 call must stop BEFORE retry #1 (total HTTP attempts == 1)
    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import BillingVerificationEvidence

    now = datetime.now(UTC)
    ev = BillingVerificationEvidence(
        provider="openrouter",
        model_id=cfg.models.tiers["S"].model_id,
        verified_billing="free",
        source="openrouter_models_api",
        verified_at=now,
        expires_at=now + timedelta(hours=1),
    )

    ledger_tight = ProviderCallLedger(max_calls=1)
    reg_tight = ProviderRegistry(
        cfg, ledger=ledger_tight, cache=ResponseCache(tmp_path / "c1.db", enabled=True)
    )
    reg_tight.record_billing_verification(ev)
    reg_tight.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(NeuroRouteError) as exc_cap:
        await reg_tight.invoke(
            "S",
            GenerationRequest(
                messages=[{"role": "user", "content": "hi"}],
                cache_namespace="r_cap",
            ),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_cap.value.code == ErrorCode.BUDGET_EXHAUSTED
    assert attempts["n"] == 1
    assert ledger_tight.total_calls == 1

    # Cap of 3 allows 1 initial + 2 retries and counts retries in ProviderUsage
    attempts["n"] = 0
    ledger_ok = ProviderCallLedger(max_calls=3)
    reg_ok = ProviderRegistry(
        cfg, ledger=ledger_ok, cache=ResponseCache(tmp_path / "c2.db", enabled=True)
    )
    reg_ok.record_billing_verification(ev)
    reg_ok.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key", transport=httpx.MockTransport(handler)
    )
    res = await reg_ok.invoke(
        "S",
        GenerationRequest(messages=[{"role": "user", "content": "hi"}], cache_namespace="r_ok"),
        strict_live=True,
        allow_mock_fallback=False,
    )
    assert res.text == "ok"
    assert attempts["n"] == 3
    assert ledger_ok.total_calls == 3
    assert ledger_ok.snapshot()["openrouter"].retries == 2


@pytest.mark.asyncio
async def test_vision_cache_key_distinguishes_different_images(tmp_path: Path) -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "vis_cache.db", enabled=True))

    def make_png(color: str) -> str:
        b = io.BytesIO()
        Image.new("RGB", (16, 16), color=color).save(b, format="PNG")
        return base64.b64encode(b.getvalue()).decode("ascii")

    img1 = make_png("red")
    img2 = make_png("blue")
    r1 = await reg.invoke(
        "VIS",
        GenerationRequest(
            messages=[{"role": "user", "content": "Image query: read chart"}],
            tier="VIS",
            image_b64=img1,
            cache_namespace="vis_iso",
        ),
    )
    r2 = await reg.invoke(
        "VIS",
        GenerationRequest(
            messages=[{"role": "user", "content": "Image query: read chart"}],
            tier="VIS",
            image_b64=img2,
            cache_namespace="vis_iso",
        ),
    )
    assert r1.cache_hit is False
    assert r2.cache_hit is False


@pytest.mark.asyncio
async def test_health_models_auto_mode_missing_verifier_key_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "groq-dummy")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = load_config()
    cfg.provider_mode = "auto"
    reg = ProviderRegistry(cfg)
    info = await reg.health_models(query_live=False)
    assert info["independent_verifier_available"] is False


@pytest.mark.asyncio
async def test_financial_guard_blocks_unknown_unpriced_and_huge_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """NR-CODEX-004: block unknown/unpriced paid calls and pre-reserve conservative bounds."""
    from datetime import UTC, datetime

    from neuroroute.providers.base import compute_max_request_cost_usd

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    http_calls = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        http_calls["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    # 1. billing="unknown" blocked EVEN when allow_paid_providers=True & budget=$10
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 10.0
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "f1_spend.db")
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "unknown"
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f1.db", enabled=False))
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key", transport=httpx.MockTransport(handler), spend_guard=reg.spend_guard
    )
    req = GenerationRequest(messages=[{"role": "user", "content": "hi"}], tier="S", max_tokens=100)
    with pytest.raises(NeuroRouteError) as exc1:
        await reg.invoke("S", req, strict_live=True)
    assert exc1.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0

    # 2. billing="paid" with YAML-only / missing PricingVerificationEvidence blocked fail-closed
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = None
    cfg.models.tiers["S"].usd_per_1k_out = None
    with pytest.raises(NeuroRouteError) as exc2:
        await reg.invoke("S", req, strict_live=True)
    assert exc2.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0

    # 3. Large max_tokens / prompt exceeding cap is blocked pre-dispatch
    cfg.policy.max_actual_cost_usd = 0.05
    cfg.policy.shared_spend_ledger_path = str(tmp_path / "f2_spend.db")
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.02
    cfg.models.tiers["S"].max_input_tokens = 32768
    reg_tight = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "f2.db", enabled=False),
        pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
    )
    now = datetime.now(UTC)
    p_ev = _sign_test_pricing(
        provider="openrouter",
        model_id=cfg.models.tiers["S"].model_id,
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        max_input_tokens=32768,
        now=now,
    )
    reg_tight.record_pricing_attestation(p_ev)
    reg_tight.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(handler),
            spend_guard=reg_tight.spend_guard,
        )
    )
    huge_req = GenerationRequest(
        messages=[{"role": "user", "content": "x" * 20000}],
        tier="S",
        max_tokens=4096,
    )
    est = compute_max_request_cost_usd(
        cfg.models.tiers["S"],
        huge_req,
        pricing_evidence=p_ev,
        pricing_trust_roots=_TEST_PRICING_ROOTS,
        token_count_result=TokenBoundResult(
            tokens=10000,
            bound_kind="exact_provider_count",
            provider="openrouter",
            model_id=cfg.models.tiers["S"].model_id,
            request_digest_sha256=compute_request_digest(
                "openrouter",
                cfg.models.tiers["S"].model_id,
                huge_req.messages,
                tools=huge_req.tools,
                tool_choice=huge_req.tool_choice,
                image_b64=huge_req.image_b64,
            ),
        ),
    )
    assert est > 0.05
    with pytest.raises(NeuroRouteError) as exc3:
        await reg_tight.invoke("S", huge_req, strict_live=True)
    assert exc3.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0


@pytest.mark.asyncio
async def test_financial_guard_conservative_reconcile_missing_cost_fail_cancel_breach_and_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """NR-CODEX-004: missing cost, dispatched fail/cancel, overrun breach, guarded streaming."""
    import asyncio
    from datetime import UTC, datetime

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 0.02
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.01
    cfg.models.tiers["S"].max_input_tokens = 4096
    req = GenerationRequest(
        messages=[{"role": "user", "content": "hello world"}],
        tier="S",
        max_tokens=500,
    )
    now = datetime.now(UTC)
    s_pricing = _sign_test_pricing(
        provider="openrouter",
        model_id=cfg.models.tiers["S"].model_id,
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.01,
        max_input_tokens=4096,
        now=now,
    )

    def _new_paid_reg(name: str, max_usd: float, ledger=None) -> ProviderRegistry:
        cfg.policy.max_actual_cost_usd = max_usd
        cfg.policy.shared_spend_ledger_path = str(tmp_path / f"{name}_spend.db")
        r = ProviderRegistry(
            cfg,
            ledger=ledger,
            cache=ResponseCache(tmp_path / f"{name}.db", enabled=False),
            pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
        )
        r.record_pricing_attestation(s_pricing)
        return r

    # 1. Missing actual cost (no usage.cost) -> charges conservative reserved bound, NOT $0.00
    def no_cost_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    reg = _new_paid_reg("r1", 0.02)
    reg.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(no_cost_handler),
            spend_guard=reg.spend_guard,
        )
    )
    await reg.invoke("S", req, strict_live=True)
    assert reg.spend_guard.spent_usd > 0.0
    assert reg.spend_guard.reserved_usd == 0.0
    assert any(
        e["event"] == "missing_actual_cost_charged_reserved" for e in reg.spend_guard.audit_events
    )
    # Exact upper bound per call is ~$0.00571 -> 3 calls (~$0.01713) fit under $0.02; 4th blocked
    await reg.invoke("S", req, strict_live=True)
    await reg.invoke("S", req, strict_live=True)
    with pytest.raises(NeuroRouteError) as exc_cap:
        await reg.invoke("S", req, strict_live=True)
    assert exc_cap.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 2. Failed dispatched HTTP 400 still retains reserved bound; pre-dispatch cap releases
    reg_err = _new_paid_reg("r2", 0.05)
    reg_err.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(lambda _: httpx.Response(400, text="bad request")),
            spend_guard=reg_err.spend_guard,
        )
    )
    with pytest.raises(NeuroRouteError):
        await reg_err.invoke("S", req, strict_live=True)
    assert reg_err.spend_guard.spent_usd > 0.0
    assert reg_err.spend_guard.reserved_usd == 0.0

    # Pre-dispatch rejection (ledger cap=0) releases reservation to $0 spent
    reg_predisp = _new_paid_reg("r3", 0.05, ledger=ProviderCallLedger(max_calls=0))
    reg_predisp.providers["openrouter"] = _attach_exact_mock_counter(
        reg_predisp.providers["openrouter"]
    )
    with pytest.raises(NeuroRouteError) as exc_budget:
        await reg_predisp.invoke("S", req, strict_live=True)
    assert exc_budget.value.code == ErrorCode.BUDGET_EXHAUSTED
    assert reg_predisp.spend_guard.spent_usd == 0.0
    assert reg_predisp.spend_guard.reserved_usd == 0.0

    # 3. CancelledError after dispatch releases reservation & charges conservative bound
    reg_cancel = _new_paid_reg("r4", 0.05)

    class _CancelProv:
        name = "openrouter"

        async def generate_once(self, _req):
            raise asyncio.CancelledError()

    reg_cancel.providers["openrouter"] = _attach_exact_mock_counter(_CancelProv())  # type: ignore[assignment]
    with pytest.raises(asyncio.CancelledError):
        await reg_cancel.invoke("S", req, strict_live=True)
    assert reg_cancel.spend_guard.spent_usd > 0.0
    assert reg_cancel.spend_guard.reserved_usd == 0.0

    # 4. Actual cost > reserved triggers breach flag blocking subsequent paid calls
    def overrun_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "expensive"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.03},
            },
        )

    reg_breach = _new_paid_reg("r5", 0.05)
    reg_breach.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(overrun_handler),
            spend_guard=reg_breach.spend_guard,
        )
    )
    await reg_breach.invoke("S", req, strict_live=True)
    assert reg_breach.spend_guard.is_breached is True
    with pytest.raises(NeuroRouteError) as exc_br:
        await reg_breach.invoke("S", req, strict_live=True)
    assert exc_br.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 5. Guarded ProviderRegistry.stream_generate enforces spend bounds and reconciles
    sse = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
    reg_stream = _new_paid_reg("r6", 0.05)
    reg_stream.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, content=sse.encode("utf-8"))
            ),
            spend_guard=reg_stream.spend_guard,
        )
    )
    chunks = [c async for c in reg_stream.stream_generate("S", req, strict_live=True)]
    assert "".join(chunks) == "hi"
    assert reg_stream.spend_guard.spent_usd > 0.0
    assert reg_stream.spend_guard.reserved_usd == 0.0


@pytest.mark.asyncio
async def test_f4_strict_upper_bound_blocks_missing_bounds_extreme_ratios_and_quotas(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """F4: unverified/expired free, quotas, missing prices/limits, ratios, reasoning."""
    import base64
    import io
    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import (
        BillingVerificationEvidence,
        compute_max_request_cost_usd,
        compute_upper_bound_input_tokens,
    )
    from PIL import Image

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")

    def _new_reg(
        sub: str,
        allow_paid: bool = True,
        cap: float = 1.0,
        *,
        record_pricing: bool = True,
        usd_per_1k_reasoning: float | None = 0.05,
        usd_per_image: float | None = 0.05,
        max_input_tokens: int = 2048,
    ) -> tuple[Any, Any, SignedPricingAttestation]:
        cfg = load_config()
        cfg.provider_mode = "auto"
        cfg.policy.allow_paid_providers = allow_paid
        cfg.policy.max_actual_cost_usd = cap
        cfg.policy.shared_spend_ledger_path = str(tmp_path / f"{sub}_spend.db")
        cfg.models.tiers["S"].provider = "openrouter"
        cfg.models.tiers["S"].billing = "paid"
        cfg.models.tiers["S"].usd_per_1k_in = 0.01
        cfg.models.tiers["S"].usd_per_1k_out = 0.02
        cfg.models.tiers["S"].max_input_tokens = max_input_tokens
        cfg.models.tiers["S"].max_reasoning_tokens = 0
        reg = ProviderRegistry(
            cfg,
            cache=ResponseCache(tmp_path / f"{sub}.db", enabled=False),
            pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
        )
        reg.providers["openrouter"] = _attach_exact_mock_counter(reg.providers["openrouter"])
        now = datetime.now(UTC)
        ev = _sign_test_pricing(
            provider="openrouter",
            model_id=cfg.models.tiers["S"].model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            usd_per_1k_reasoning=usd_per_1k_reasoning,
            usd_per_image=usd_per_image,
            max_input_tokens=max_input_tokens,
            now=now,
        )
        if record_pricing:
            reg.record_pricing_attestation(ev)
        return cfg, reg, ev

    # 1. Missing pricing verification blocks paid invocation even when YAML has rates
    cfg_np, reg_np, _ = _new_reg("no_pricing_ev", record_pricing=False)
    with pytest.raises(NeuroRouteError) as exc_np:
        await reg_np.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=50),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_np.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 2. Missing image pricing blocks image requests; valid usd_per_image charges image cost
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color="green").save(buf, format="PNG")
    img_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    cfg_img, reg_img, ev_img_none = _new_reg("img", usd_per_image=None)
    cfg_img.models.tiers["S"].usd_per_image = None
    with pytest.raises(NeuroRouteError) as exc_img:
        await reg_img.invoke(
            "S",
            GenerationRequest(
                messages=[{"role": "user", "content": "describe"}],
                max_tokens=50,
                image_b64=img_uri,
            ),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_img.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert ev_img_none.usd_per_image is None

    now_img = datetime.now(UTC)
    ev_with_img = _sign_test_pricing(
        provider="openrouter",
        model_id=cfg_img.models.tiers["S"].model_id,
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        usd_per_image=0.05,
        max_input_tokens=2048,
        now=now_img,
    )
    img_req = GenerationRequest(
        messages=[{"role": "user", "content": "describe"}],
        max_tokens=50,
        image_b64=img_uri,
    )
    cost_with_img = compute_max_request_cost_usd(
        cfg_img.models.tiers["S"],
        img_req,
        pricing_evidence=ev_with_img,
        pricing_trust_roots=_TEST_PRICING_ROOTS,
        token_count_result=TokenBoundResult(
            tokens=300,
            bound_kind="exact_provider_count",
            provider="openrouter",
            model_id=cfg_img.models.tiers["S"].model_id,
            request_digest_sha256=compute_request_digest(
                "openrouter",
                cfg_img.models.tiers["S"].model_id,
                img_req.messages,
                image_b64=img_uri,
            ),
            image_count=1,
            image_tokens_bounded=True,
        ),
    )
    assert cost_with_img >= 0.05

    # 3. Extreme input token ratio (4-byte emoji storm) exceeds char/2 and enforces max_input_tokens
    cfg_ext, reg_ext, _ = _new_reg("ext", max_input_tokens=1000)
    emoji_msg = [{"role": "user", "content": "🎉" * 400}]  # 400 chars, 1600 UTF-8 bytes
    assert compute_upper_bound_input_tokens(emoji_msg) >= 1600
    with pytest.raises(NeuroRouteError) as exc_lim:
        await reg_ext.invoke(
            "S",
            GenerationRequest(messages=emoji_msg, max_tokens=50),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_lim.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 4. Reasoning token budget included in max cost & sent to OpenRouter/Gemini/Groq
    cfg_r, reg_r, ev_r = _new_reg("reason", usd_per_1k_reasoning=0.05)
    cfg_r.models.tiers["S"].max_reasoning_tokens = 1000
    cfg_r.models.tiers["S"].usd_per_1k_reasoning = 0.05
    r_req = GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=100)
    r_cost = compute_max_request_cost_usd(
        cfg_r.models.tiers["S"],
        r_req,
        pricing_evidence=ev_r,
        pricing_trust_roots=_TEST_PRICING_ROOTS,
        token_count_result=TokenBoundResult(
            tokens=50,
            bound_kind="exact_provider_count",
            provider="openrouter",
            model_id=cfg_r.models.tiers["S"].model_id,
            request_digest_sha256=compute_request_digest(
                "openrouter",
                cfg_r.models.tiers["S"].model_id,
                r_req.messages,
            ),
        ),
    )
    assert r_cost >= 0.05  # includes 1000 reasoning tokens @ $0.05/1k

    seen_or_bodies: list[dict] = []

    def or_payload_handler(request: httpx.Request) -> httpx.Response:
        seen_or_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.01},
            },
        )

    reg_r.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(or_payload_handler),
            spend_guard=reg_r.spend_guard,
        )
    )
    await reg_r.invoke("S", r_req, strict_live=True, allow_mock_fallback=False)
    assert seen_or_bodies[0]["max_tokens"] == 100
    assert seen_or_bodies[0]["reasoning"] == {"max_tokens": 1000}

    # 5. Unverified/expired free blocked; fresh verification + free quota separate from USD
    def or_free_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "free ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0},
            },
        )

    cfg_f, reg_f, _ = _new_reg("free", allow_paid=False, cap=0.0, record_pricing=False)
    cfg_f.models.tiers["S"].billing = "free"
    cfg_f.models.tiers["S"].provider = "openrouter"
    reg_f.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(or_free_handler),
        spend_guard=reg_f.spend_guard,
    )
    with pytest.raises(NeuroRouteError) as exc_uf:
        await reg_f.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "q1"}], max_tokens=10),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_uf.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # Expired evidence must also fail closed
    old = datetime.now(UTC) - timedelta(hours=2)
    reg_f.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id=cfg_f.models.tiers["S"].model_id,
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=old - timedelta(hours=1),
            expires_at=old,
        )
    )
    with pytest.raises(NeuroRouteError) as exc_exp:
        await reg_f.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "q2"}], max_tokens=10),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_exp.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # Fresh verified free with RPM=1 quota allows 1st request ($0 spent) and rate-limits 2nd
    now = datetime.now(UTC)
    reg_f.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id=cfg_f.models.tiers["S"].model_id,
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
            free_rpm_limit=1,
        )
    )
    await reg_f.invoke(
        "S",
        GenerationRequest(messages=[{"role": "user", "content": "q3"}], max_tokens=10),
        strict_live=True,
        allow_mock_fallback=False,
    )
    assert reg_f.spend_guard.spent_usd == 0.0
    with pytest.raises(NeuroRouteError) as exc_rpm:
        await reg_f.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "q4"}], max_tokens=10),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_rpm.value.code == ErrorCode.RATE_LIMITED

    # 6. Retry + fallback reserve separately and stop when remaining cap exhausted
    cfg_rf, reg_rf, _ = _new_reg("rf", allow_paid=True, cap=0.015)
    cfg_rf.models.tiers["S"].fallback_chain = ["M"]
    cfg_rf.models.tiers["M"].provider = "openrouter"
    cfg_rf.models.tiers["M"].billing = "paid"
    cfg_rf.models.tiers["M"].usd_per_1k_in = 0.01
    cfg_rf.models.tiers["M"].usd_per_1k_out = 0.02
    cfg_rf.models.tiers["M"].max_input_tokens = 2048
    now_m = datetime.now(UTC)
    reg_rf.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id=cfg_rf.models.tiers["M"].model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=2048,
            now=now_m,
        )
    )
    rf_attempts = {"n": 0}

    def retry_then_cap(_req: httpx.Request) -> httpx.Response:
        rf_attempts["n"] += 1
        return httpx.Response(429, text="rate limit")

    reg_rf.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(retry_then_cap),
            spend_guard=reg_rf.spend_guard,
        )
    )
    with pytest.raises(NeuroRouteError) as exc_rf:
        await reg_rf.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "retry"}], max_tokens=500),
            strict_live=True,
            allow_mock_fallback=False,
        )
    # 1st attempt charges ~0.01061; retry attempt needs another ~0.01061 (> 0.015 cap) -> stops!
    assert exc_rf.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert rf_attempts["n"] == 1
    assert reg_rf.spend_guard.spent_usd <= 0.015


@pytest.mark.asyncio
async def test_f4_cross_process_shared_sqlite_ledger_and_unshared_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """F4: multi-worker PaidSpendGuard enforces one shared SQLite cap across OS processes."""
    import os
    import subprocess
    import sys
    from datetime import UTC, datetime

    # 1. Explicit unshared-worker / multi-host configuration must block paid execution
    unshared_guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=tmp_path / "u.db",
        shared_ledger_guaranteed=False,
    )
    with pytest.raises(NeuroRouteError) as exc_unshared:
        await unshared_guard.check_and_reserve("openrouter", "m", "paid", estimated_cost_usd=0.01)
    assert exc_unshared.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 2. Spawn 4 concurrent OS processes sharing ONE SQLite spend_ledger.db under a $0.05 cap
    shared_db = tmp_path / "shared_spend.db"
    setup_guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=0.05,
        spend_ledger_path=shared_db,
        pricing_trust_roots=_TEST_PRICING_ROOTS,
    )
    now = datetime.now(UTC)
    setup_guard.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id="m",
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=4096,
            now=now,
        )
    )
    backend_dir = str(Path(__file__).resolve().parents[1])
    worker_script = """
import asyncio, os, pathlib
from neuroroute.providers.base import PaidSpendGuard
from neuroroute.core.schemas import NeuroRouteError

db = pathlib.Path(os.environ['SHARED_DB'])
guard = PaidSpendGuard(
    allow_paid_providers=True,
    max_actual_cost_usd=0.05,
    spend_ledger_path=db,
    pricing_trust_roots={'test-pricing-k1': b'test-pricing-secret-value-round4'},
)

async def run():
    ok = 0
    for _ in range(3):
        try:
            r = await guard.check_and_reserve(
                'openrouter',
                'm',
                'paid',
                estimated_cost_usd=0.015,
                token_bound_kind='exact_provider_count',
            )
            await asyncio.sleep(0.05)
            await guard.mark_dispatched(r.reservation_id)
            await guard.reconcile(
                r.reservation_id,
                None,
                billing='paid',
                call_dispatched=True,
                provider='openrouter',
                model_id='m',
            )
            ok += 1
        except NeuroRouteError:
            pass
    print(f'OK={ok}')

asyncio.run(run())
"""
    env = {**os.environ, "PYTHONPATH": backend_dir}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_script],
            env={**env, "SHARED_DB": str(shared_db)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    total_ok = 0
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, f"worker failed: {err}"
        for ln in out.splitlines():
            if ln.startswith("OK="):
                total_ok += int(ln.split("=", 1)[1])

    # Cap $0.05 / $0.015 per call => AT MOST 3 calls across ALL 4 OS processes combined
    assert total_ok == 3
    inspector = PaidSpendGuard(
        allow_paid_providers=True, max_actual_cost_usd=0.05, spend_ledger_path=shared_db
    )
    assert inspector.spent_usd == pytest.approx(0.045, abs=1e-9)
    assert inspector.reserved_usd == 0.0


@pytest.mark.asyncio
async def test_f4_round3_structured_bounds_pricing_tpm_ids_crash_and_streaming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Round 3 F4 (A-G): token structures, pricing evidence, TPM, IDs, crash & stream."""
    import os
    import subprocess
    import sys
    from datetime import UTC, datetime, timedelta

    from neuroroute.core.config import ModelTierConfig
    from neuroroute.providers.base import (
        BillingVerificationEvidence,
        PricingVerificationEvidence,
        compute_max_request_cost_usd,
        estimate_conservative_input_tokens,
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    now = datetime.now(UTC)

    # A. Provider-specific structured request estimation & fail-closed checks
    structured_msgs = [
        {"role": "system", "content": "You use tools.", "name": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect chart and sum numbers."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"sum": 42}'},
    ]
    tools_def = [
        {
            "type": "function",
            "function": {
                "name": "add",
                "parameters": {"type": "object", "properties": {"a": {"type": "number"}}},
            },
        }
    ]
    est_or = estimate_conservative_input_tokens(
        structured_msgs,
        model_id="openai/gpt-4o",
        provider="openrouter",
        tools=tools_def,
        tool_choice="auto",
    )
    assert est_or.bound_kind == "conservative_estimate"
    assert est_or.estimation_mode == "conservative_estimate"
    assert est_or.image_count == 1
    assert est_or.image_tokens_bounded is False
    assert est_or.tool_schema_tokens > 64
    assert est_or.tokens > 200

    # Unsupported content part type / unsupported provider / Gemini+tools must fail closed
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [{"role": "user", "content": [{"type": "audio_input", "data": "..."}]}],
            provider="openrouter",
        )
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [{"role": "user", "content": "hi"}], provider="unknown_vendor"
        )
    with pytest.raises(NeuroRouteError):
        estimate_conservative_input_tokens(
            [{"role": "user", "content": "hi"}], provider="gemini", tools=tools_def
        )

    # B. Explicit SignedPricingAttestation (no silent reasoning fallback)
    tier_paid = ModelTierConfig(
        provider="openrouter",
        model_id="openai/gpt-oss-120b",
        family="gpt-oss",
        billing="paid",
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        max_input_tokens=4096,
        max_reasoning_tokens=500,
    )
    # Missing reasoning pricing MUST fail even though usd_per_1k_out=0.02 exists!
    ev_no_reason = _sign_test_pricing(
        provider="openrouter",
        model_id="openai/gpt-oss-120b",
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        usd_per_1k_reasoning=None,
        max_input_tokens=4096,
        now=now,
    )
    with pytest.raises(NeuroRouteError, match="usd_per_1k_reasoning"):
        compute_max_request_cost_usd(
            tier_paid,
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=50),
            pricing_evidence=ev_no_reason,
            pricing_trust_roots=_TEST_PRICING_ROOTS,
            token_count_result=TokenBoundResult(
                tokens=50,
                bound_kind="exact_provider_count",
                provider="openrouter",
                model_id="openai/gpt-oss-120b",
                request_digest_sha256=compute_request_digest(
                    "openrouter",
                    "openai/gpt-oss-120b",
                    [{"role": "user", "content": "hi"}],
                ),
            ),
        )

    # Unsigned PricingVerificationEvidence rejected
    with pytest.raises(ValueError, match="Unsigned PricingVerificationEvidence"):
        PaidSpendGuard(
            allow_paid_providers=True, max_actual_cost_usd=1.0, spend_ledger_path=tmp_path / "b.db"
        ).record_pricing_verification(
            PricingVerificationEvidence(
                provider="openrouter",
                model_id="m",
                usd_per_1k_in=0.01,
                usd_per_1k_out=0.02,
                max_input_tokens=4096,
                source="manual_guess",
                verified_at=now,
                effective_date=now,
                expires_at=now + timedelta(hours=1),
            )
        )

    # C. Free-tier TPM quota enforced across processes atomically (invoke & OpenRouter streaming)
    tpm_db = tmp_path / "tpm_shared.db"
    tpm_guard = PaidSpendGuard(
        allow_paid_providers=False, max_actual_cost_usd=0.0, spend_ledger_path=tpm_db
    )
    tpm_guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id="free-tpm-model",
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
            free_rpm_limit=100,
            free_tpm_limit=1000,  # 2 requests of ~600 estimated tokens > 1000 => only 1 fits!
        )
    )
    # Streaming free-tier TPM limit also enforced in OpenRouterProvider.stream_generate
    sse_free = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
    prov_free = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, content=sse_free.encode("utf-8"))
        ),
        spend_guard=tpm_guard,
    )
    req_600 = GenerationRequest(
        model_id="free-tpm-model",
        billing="free",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=530,
    )
    got_free = [c async for c in prov_free.stream_generate(req_600)]
    assert "".join(got_free) == "ok"
    with pytest.raises(NeuroRouteError) as exc_tpm_stream:
        _ = [c async for c in prov_free.stream_generate(req_600)]
    assert exc_tpm_stream.value.code == ErrorCode.RATE_LIMITED

    # Cross-process free TPM check on another model with limit=500 and ~260 tokens/call => max 1
    tpm_guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="groq",
            model_id="free-mp-model",
            verified_billing="free",
            source="groq_account_probe",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
            free_rpm_limit=100,
            free_tpm_limit=500,
        )
    )
    backend_dir = str(Path(__file__).resolve().parents[1])
    tpm_worker = """
import asyncio, os, pathlib
from neuroroute.providers.base import PaidSpendGuard
from neuroroute.core.schemas import NeuroRouteError

guard = PaidSpendGuard(spend_ledger_path=pathlib.Path(os.environ['TPM_DB']))
async def main():
    ok = 0
    for _ in range(2):
        try:
            await guard.check_and_consume_free_quota(
                'groq', 'free-mp-model', rpm_limit=100, tpm_limit=500, estimated_tokens=300
            )
            ok += 1
        except NeuroRouteError:
            pass
    print(f'OK={ok}')
asyncio.run(main())
"""
    mp_procs = [
        subprocess.Popen(
            [sys.executable, "-c", tpm_worker],
            env={**os.environ, "PYTHONPATH": backend_dir, "TPM_DB": str(tpm_db)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    mp_ok = 0
    for p in mp_procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, err
        for ln in out.splitlines():
            if ln.startswith("OK="):
                mp_ok += int(ln.split("=", 1)[1])
    assert mp_ok == 1

    # D. Exact reservation_id lookup (equal-value reservations do not collide; duplicate rejected)
    id_db = tmp_path / "id_ledger.db"
    id_guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=id_db,
        pricing_trust_roots=_TEST_PRICING_ROOTS,
    )
    id_guard.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id="m-eq",
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=4096,
            now=now,
        )
    )
    r_a = await id_guard.check_and_reserve(
        "openrouter", "m-eq", "paid", 0.015, token_bound_kind="exact_provider_count"
    )
    r_b = await id_guard.check_and_reserve(
        "openrouter", "m-eq", "paid", 0.015, token_bound_kind="exact_provider_count"
    )
    assert r_a.reservation_id != r_b.reservation_id
    await id_guard.mark_dispatched(r_b.reservation_id)
    await id_guard.reconcile(
        r_b.reservation_id, 0.005, billing="paid", provider="openrouter", model_id="m-eq"
    )
    rows_by_id = {r["reservation_id"]: r for r in id_guard.get_reservations()}
    assert rows_by_id[r_b.reservation_id]["status"] == "settled"
    assert rows_by_id[r_a.reservation_id]["status"] == "reserved"
    assert id_guard.spent_usd == pytest.approx(0.005)
    assert id_guard.reserved_usd == pytest.approx(0.015)
    # Duplicate and unknown reservation settlement rejected
    with pytest.raises(NeuroRouteError):
        await id_guard.reconcile(r_b.reservation_id, 0.005)
    with pytest.raises(NeuroRouteError):
        await id_guard.reconcile("res_nonexistent_id", 0.005)

    # E. Crash recovery: never-dispatched released; dispatched retained until reconciled
    released = await id_guard.recover_never_dispatched_reservations()
    assert released == [r_a.reservation_id]
    assert id_guard.reserved_usd == 0.0

    r_crash = await id_guard.check_and_reserve(
        "openrouter", "m-eq", "paid", 0.02, token_bound_kind="exact_provider_count"
    )
    await id_guard.mark_dispatched(r_crash.reservation_id)
    assert await id_guard.recover_never_dispatched_reservations() == []
    assert id_guard.reserved_usd == pytest.approx(0.02)
    with pytest.raises(ValueError):
        await id_guard.reconcile_dispatched_reservation(r_crash.reservation_id)
    settled_crash = await id_guard.reconcile_dispatched_reservation(
        r_crash.reservation_id, assume_worst_case=True
    )
    assert settled_crash == pytest.approx(0.02)
    assert id_guard.reserved_usd == 0.0
    assert id_guard.spent_usd == pytest.approx(0.025)

    # F. No silent temp fallback when explicit persistent shared ledger path is missing
    cfg_no_ledger = load_config()
    cfg_no_ledger.provider_mode = "auto"
    cfg_no_ledger.policy.allow_paid_providers = True
    cfg_no_ledger.policy.max_actual_cost_usd = 1.0
    cfg_no_ledger.policy.shared_spend_ledger_path = None
    cfg_no_ledger.models.tiers["S"].provider = "openrouter"
    cfg_no_ledger.models.tiers["S"].billing = "paid"
    reg_no_ledger = ProviderRegistry(
        cfg_no_ledger,
        cache=ResponseCache(tmp_path / "cache_only.db", enabled=False),
        pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
    )
    reg_no_ledger.providers["openrouter"] = _attach_exact_mock_counter(
        reg_no_ledger.providers["openrouter"]
    )
    reg_no_ledger.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id=cfg_no_ledger.models.tiers["S"].model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=4096,
            now=now,
        )
    )
    with pytest.raises(NeuroRouteError, match="spend_ledger_path"):
        await reg_no_ledger.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=50),
            strict_live=True,
            allow_mock_fallback=False,
        )
    # Distinct ledger files have distinct ledger_ids
    g1 = PaidSpendGuard(
        allow_paid_providers=True, max_actual_cost_usd=1.0, spend_ledger_path=tmp_path / "g1.db"
    )
    g2 = PaidSpendGuard(
        allow_paid_providers=True, max_actual_cost_usd=1.0, spend_ledger_path=tmp_path / "g2.db"
    )
    assert g1.ledger_id != g2.ledger_id

    # G. Streaming: error, cancel, fallback, and reconcile failure retain conservative exposure
    cfg_st = load_config()
    cfg_st.provider_mode = "auto"
    cfg_st.policy.allow_paid_providers = True
    cfg_st.policy.max_actual_cost_usd = 1.0
    cfg_st.policy.shared_spend_ledger_path = str(tmp_path / "stream_err_fb.db")
    cfg_st.models.tiers["S"].provider = "openrouter"
    cfg_st.models.tiers["S"].billing = "paid"
    cfg_st.models.tiers["S"].fallback_chain = ["M"]
    cfg_st.models.tiers["M"].provider = "openrouter"
    cfg_st.models.tiers["M"].billing = "paid"
    reg_st = ProviderRegistry(
        cfg_st,
        cache=ResponseCache(tmp_path / "sc1.db", enabled=False),
        pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
    )
    for t_name in ("S", "M"):
        reg_st.record_pricing_attestation(
            _sign_test_pricing(
                provider="openrouter",
                model_id=cfg_st.models.tiers[t_name].model_id,
                usd_per_1k_in=0.01,
                usd_per_1k_out=0.02,
                max_input_tokens=4096,
                now=now,
            )
        )

    def stream_fb_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] == cfg_st.models.tiers["S"].model_id:
            return httpx.Response(500, text="primary stream failed")
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"fb1"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"fb2"}}]}\n\n'
            b"data: [DONE]\n\n",
        )

    reg_st.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(stream_fb_handler),
            spend_guard=reg_st.spend_guard,
        )
    )
    st_req = GenerationRequest(messages=[{"role": "user", "content": "stream"}], max_tokens=100)
    fb_chunks = [c async for c in reg_st.stream_generate("S", st_req, strict_live=True)]
    assert "".join(fb_chunks) == "fb1fb2"
    # Primary dispatched & failed + fallback succeeded => 2 settled reservations, non-zero spent
    settled_rows = reg_st.spend_guard.get_reservations(status="settled")
    assert len(settled_rows) == 2
    assert reg_st.spend_guard.spent_usd > 0.0
    assert reg_st.spend_guard.reserved_usd == 0.0

    # Client cancellation mid-stream retains conservative spend accounting
    cfg_st.policy.shared_spend_ledger_path = str(tmp_path / "stream_cancel.db")
    reg_sc = ProviderRegistry(
        cfg_st,
        cache=ResponseCache(tmp_path / "sc2.db", enabled=False),
        pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
    )
    reg_sc.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id=cfg_st.models.tiers["S"].model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=4096,
            now=now,
        )
    )
    reg_sc.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    content=b'data: {"choices":[{"delta":{"content":"c1"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":"c2"}}]}\n\n'
                    b"data: [DONE]\n\n",
                )
            ),
            spend_guard=reg_sc.spend_guard,
        )
    )
    gen = reg_sc.stream_generate("S", st_req, strict_live=True)
    first = await anext(gen)
    assert first == "c1"
    await gen.aclose()
    assert reg_sc.spend_guard.spent_usd > 0.0
    assert reg_sc.spend_guard.reserved_usd == 0.0

    # Injected reconciliation failure during stream retains conservative reserved_usd exposure!
    cfg_st.models.tiers["S"].fallback_chain = []
    cfg_st.policy.shared_spend_ledger_path = str(tmp_path / "stream_rec_fail.db")
    reg_rf = ProviderRegistry(
        cfg_st,
        cache=ResponseCache(tmp_path / "sc3.db", enabled=False),
        pricing_trust_roots=dict(_TEST_PRICING_ROOTS),
    )
    reg_rf.record_pricing_attestation(
        _sign_test_pricing(
            provider="openrouter",
            model_id=cfg_st.models.tiers["S"].model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            max_input_tokens=4096,
            now=now,
        )
    )
    sse_ok = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
    reg_rf.providers["openrouter"] = _attach_exact_mock_counter(
        OpenRouterProvider(
            api_key="or-test-key",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=sse_ok)),
            spend_guard=reg_rf.spend_guard,
        )
    )

    async def _boom_reconcile(*args, **kwargs):
        raise RuntimeError("injected sqlite reconcile outage")

    monkeypatch.setattr(reg_rf.spend_guard, "reconcile", _boom_reconcile)
    with pytest.raises(RuntimeError, match="injected sqlite reconcile outage"):
        _ = [c async for c in reg_rf.stream_generate("S", st_req, strict_live=True)]
    # Reservation remains 'dispatched' and conservative reserved_usd exposure stays counted!
    assert reg_rf.spend_guard.reserved_usd > 0.0
    assert len(reg_rf.spend_guard.get_reservations(status="dispatched")) == 1


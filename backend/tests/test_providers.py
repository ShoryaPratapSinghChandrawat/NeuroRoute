"""Tests for MockProvider determinism, rate limiter, cache, ledger, spend guard, and health."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path

import httpx
import pytest
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, MockScenarioContext, NeuroRouteError
from neuroroute.providers.base import (
    GenerationRequest,
    PaidSpendGuard,
    ProviderCallLedger,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.ratelimit import TokenBucketRateLimiter
from neuroroute.providers.registry import ProviderRegistry
from PIL import Image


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
    guard = PaidSpendGuard(allow_paid_providers=False, max_actual_cost_usd=0.0)

    # Mock is always allowed
    assert await guard.check_and_reserve("mock", "mock-small-v1", "free") == 0.0
    assert await guard.check_and_reserve("mock", "mock-small-v1", "unknown") == 0.0

    # Live free is allowed
    assert await guard.check_and_reserve("groq", "llama-3.1-8b-instant", "free") == 0.0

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
    ledger_tight = ProviderCallLedger(max_calls=1)
    reg_tight = ProviderRegistry(
        cfg, ledger=ledger_tight, cache=ResponseCache(tmp_path / "c1.db", enabled=True)
    )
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

    # 2. billing="paid" with missing USD pricing blocked fail-closed
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = None
    cfg.models.tiers["S"].usd_per_1k_out = None
    with pytest.raises(NeuroRouteError) as exc2:
        await reg.invoke("S", req, strict_live=True)
    assert exc2.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert http_calls["n"] == 0

    # 3. Large max_tokens / prompt exceeding cap is blocked pre-dispatch
    cfg.policy.max_actual_cost_usd = 0.05
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.02
    reg_tight = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f2.db", enabled=False))
    reg_tight.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(handler),
        spend_guard=reg_tight.spend_guard,
    )
    huge_req = GenerationRequest(
        messages=[{"role": "user", "content": "x" * 20000}],
        tier="S",
        max_tokens=4096,
    )
    est = compute_max_request_cost_usd(cfg.models.tiers["S"], huge_req)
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

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 0.02
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.01
    req = GenerationRequest(
        messages=[{"role": "user", "content": "hello world"}],
        tier="S",
        max_tokens=500,
    )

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

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "r1.db", enabled=False))
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(no_cost_handler),
        spend_guard=reg.spend_guard,
    )
    await reg.invoke("S", req, strict_live=True)
    assert reg.spend_guard.spent_usd > 0.0
    assert reg.spend_guard.reserved_usd == 0.0
    assert any(
        e["event"] == "missing_actual_cost_charged_reserved" for e in reg.spend_guard.audit_events
    )
    # 3rd call (total 3 > $0.02 cap since each ~0.0072) is blocked on budget exhaustion
    await reg.invoke("S", req, strict_live=True)
    with pytest.raises(NeuroRouteError) as exc_cap:
        await reg.invoke("S", req, strict_live=True)
    assert exc_cap.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 2. Failed dispatched HTTP 400 still retains reserved bound; pre-dispatch cap releases
    cfg.policy.max_actual_cost_usd = 0.05
    reg_err = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "r2.db", enabled=False))
    reg_err.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(lambda _: httpx.Response(400, text="bad request")),
        spend_guard=reg_err.spend_guard,
    )
    with pytest.raises(NeuroRouteError):
        await reg_err.invoke("S", req, strict_live=True)
    assert reg_err.spend_guard.spent_usd > 0.0
    assert reg_err.spend_guard.reserved_usd == 0.0

    # Pre-dispatch rejection (ledger cap=0) releases reservation to $0 spent
    reg_predisp = ProviderRegistry(
        cfg,
        ledger=ProviderCallLedger(max_calls=0),
        cache=ResponseCache(tmp_path / "r3.db", enabled=False),
    )
    with pytest.raises(NeuroRouteError) as exc_budget:
        await reg_predisp.invoke("S", req, strict_live=True)
    assert exc_budget.value.code == ErrorCode.BUDGET_EXHAUSTED
    assert reg_predisp.spend_guard.spent_usd == 0.0
    assert reg_predisp.spend_guard.reserved_usd == 0.0

    # 3. CancelledError after dispatch releases reservation & charges conservative bound
    reg_cancel = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "r4.db", enabled=False))

    class _CancelProv:
        name = "openrouter"

        async def generate_once(self, _req):
            raise asyncio.CancelledError()

    reg_cancel.providers["openrouter"] = _CancelProv()  # type: ignore[assignment]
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

    reg_breach = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "r5.db", enabled=False))
    reg_breach.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(overrun_handler),
        spend_guard=reg_breach.spend_guard,
    )
    await reg_breach.invoke("S", req, strict_live=True)
    assert reg_breach.spend_guard.is_breached is True
    with pytest.raises(NeuroRouteError) as exc_br:
        await reg_breach.invoke("S", req, strict_live=True)
    assert exc_br.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # 5. Guarded ProviderRegistry.stream_generate enforces spend bounds and reconciles
    sse = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
    reg_stream = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "r6.db", enabled=False))
    reg_stream.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=sse.encode("utf-8"))),
        spend_guard=reg_stream.spend_guard,
    )
    chunks = [c async for c in reg_stream.stream_generate("S", req, strict_live=True)]
    assert "".join(chunks) == "hi"
    assert reg_stream.spend_guard.spent_usd > 0.0
    assert reg_stream.spend_guard.reserved_usd == 0.0

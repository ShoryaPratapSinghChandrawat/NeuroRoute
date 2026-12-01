"""Mocked HTTP tests for OpenRouterProvider, registry, pricing, reasoning, streaming, and guards."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.eval.smoke import required_live_providers, run_smoke_test
from neuroroute.providers.base import GenerationRequest, PaidSpendGuard, ProviderCallLedger
from neuroroute.providers.openrouter import OpenRouterProvider, classify_openrouter_pricing
from neuroroute.providers.registry import ProviderRegistry


def test_pricing_classification_and_unknown_blocked_by_spend_guard() -> None:
    assert classify_openrouter_pricing({"prompt": "0", "completion": "0"}) == "free"
    assert classify_openrouter_pricing({"prompt": "0.000001", "completion": "0.000002"}) == "paid"
    assert classify_openrouter_pricing(None) == "unknown"
    assert classify_openrouter_pricing({"prompt": "bad"}) == "unknown"


@pytest.mark.asyncio
async def test_openrouter_auth_base_url_models_and_key_info() -> None:
    seen: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.headers.get("Authorization", "")))
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"data": [{"id": "global/model-a"}]})
        if request.url.path == "/api/v1/models/user":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "openai/gpt-oss-20b", "pricing": {"prompt": "0", "completion": "0"}},
                        {
                            "id": "openai/gpt-oss-120b",
                            "pricing": {"prompt": "0.0002", "completion": "0.0006"},
                        },
                    ]
                },
            )
        if request.url.path == "/api/v1/key":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "usage": 0.12,
                        "limit": 5.0,
                        "limit_remaining": 4.88,
                        "is_free_tier": True,
                    }
                },
            )
        return httpx.Response(404)

    prov = OpenRouterProvider(api_key="or-secret-test-key", transport=httpx.MockTransport(handler))
    assert prov.base_url == "https://openrouter.ai/api/v1"
    global_models = await prov.list_models()
    user_models = await prov.list_user_models()
    key_info = await prov.get_key_info()

    assert global_models == ["global/model-a"]
    assert [m["id"] for m in user_models] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    assert user_models[0]["pricing_class"] == "free"
    assert user_models[1]["pricing_class"] == "paid"
    assert key_info["valid"] is True
    assert key_info["limit_remaining"] == 4.88
    assert "or-secret-test-key" not in json.dumps(key_info)
    assert all(auth == "Bearer or-secret-test-key" for _, _, auth in seen)
    assert all(url.startswith("https://openrouter.ai/api/v1/") for _, url, _ in seen)


@pytest.mark.asyncio
async def test_openrouter_generate_usage_cost_and_reasoning_isolation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b:exact-rev",
                "choices": [
                    {
                        "message": {
                            "content": "Paris is the capital of France.\nCONFIDENCE: 0.95",
                            "reasoning": "INTERNAL_CHAIN_OF_THOUGHT_MUST_NOT_LEAK",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 30},
                    "cost": 0.00042,
                },
            },
        )

    prov = OpenRouterProvider(api_key="or-key", transport=httpx.MockTransport(handler))
    res = await prov.generate(
        GenerationRequest(
            tier="L",
            model_id="openai/gpt-oss-120b",
            family="gpt-oss",
            messages=[{"role": "user", "content": "Capital of France?"}],
        )
    )
    assert res.provider == "openrouter"
    assert res.resolved_model_id == "openai/gpt-oss-120b:exact-rev"
    assert res.tokens_in == 25
    assert res.tokens_out == 40
    assert res.actual_provider_cost is not None
    assert res.actual_provider_cost.amount == pytest.approx(0.00042)
    assert "Paris" in res.text
    assert "INTERNAL_CHAIN_OF_THOUGHT_MUST_NOT_LEAK" not in res.text


@pytest.mark.asyncio
async def test_openrouter_streaming_never_leaks_reasoning() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"reasoning":"SECRET_THINK"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    from datetime import UTC, datetime, timedelta

    from neuroroute.providers.base import BillingVerificationEvidence

    prov = OpenRouterProvider(api_key="or-key", transport=httpx.MockTransport(handler))
    # Unverified free billing must fail closed before verifying
    with pytest.raises(NeuroRouteError) as exc_unver:
        async for _ in prov.stream_generate(
            GenerationRequest(
                tier="S",
                model_id="openai/gpt-oss-20b",
                family="gpt-oss",
                billing="free",
                messages=[{"role": "user", "content": "Hi"}],
            )
        ):
            pass
    assert exc_unver.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    now = datetime.now(UTC)
    prov.spend_guard.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id="openai/gpt-oss-20b",
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    chunks = [
        c
        async for c in prov.stream_generate(
            GenerationRequest(
                tier="S",
                model_id="openai/gpt-oss-20b",
                family="gpt-oss",
                billing="free",
                messages=[{"role": "user", "content": "Hi"}],
            )
        )
    ]
    joined = "".join(chunks)
    assert joined == "Hello world"
    assert "SECRET_THINK" not in joined

    # Direct streaming with unknown or paid billing must fail closed
    for blocked_billing in ("unknown", "paid"):
        with pytest.raises(NeuroRouteError) as exc_blk:
            async for _ in prov.stream_generate(
                GenerationRequest(
                    tier="S",
                    model_id="openai/gpt-oss-20b",
                    family="gpt-oss",
                    billing=blocked_billing,
                    messages=[{"role": "user", "content": "Hi"}],
                )
            ):
                pass
        assert exc_blk.value.code == ErrorCode.PAID_PROVIDER_BLOCKED


@pytest.mark.asyncio
async def test_openrouter_errors_and_retry_on_429() -> None:
    attempts = {"n": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 2:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": "Recovered"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    prov = OpenRouterProvider(api_key="or-key", transport=httpx.MockTransport(retry_handler))
    res = await prov.generate(
        GenerationRequest(
            tier="S",
            model_id="openai/gpt-oss-20b",
            family="gpt-oss",
            messages=[{"role": "user", "content": "Ping"}],
        )
    )
    assert attempts["n"] == 2
    assert res.text == "Recovered"

    # 401 -> normalized NeuroRouteError
    prov_401 = OpenRouterProvider(
        api_key="bad-key", transport=httpx.MockTransport(lambda _: httpx.Response(401))
    )
    with pytest.raises(NeuroRouteError) as exc:
        await prov_401.generate(
            GenerationRequest(
                tier="S",
                model_id="openai/gpt-oss-20b",
                family="gpt-oss",
                messages=[{"role": "user", "content": "Ping"}],
            )
        )
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_registry_distinguishes_openrouter_from_groq_and_smoke_is_provider_aware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-only-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-only-secret")

    cfg = load_config()
    # Temporarily point S/M/L in memory (NOT on disk) to openrouter
    for t in ("S", "M", "L"):
        cfg.models.tiers[t].provider = "openrouter"
    assert required_live_providers(cfg) == ["gemini", "openrouter"]

    reg = ProviderRegistry(cfg)
    assert reg._provider_has_key("openrouter") is True
    assert reg._provider_has_key("groq") is False
    assert reg._provider_has_key("gemini") is True

    # Smoke fails BEFORE generation when configured model_id is not in OpenRouter account list
    reg.providers["openrouter"].get_key_info = AsyncMock(return_value={"valid": True})  # type: ignore[attr-defined]
    reg.providers["openrouter"].list_user_models = AsyncMock(  # type: ignore[attr-defined]
        return_value=[{"id": "openai/gpt-oss-20b", "pricing_class": "free"}]
    )
    reg.providers["gemini"].list_models = AsyncMock(return_value=["gemini-3.8-flash"])
    reg.providers["openrouter"].generate = AsyncMock(side_effect=AssertionError("Must not call!"))

    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    res = await run_smoke_test(cfg, reg, ret, dry_run=False, max_live_calls=5)
    assert res["status"] == "FAILED_MODEL_AVAILABILITY"
    assert "or-only-secret" not in json.dumps(res)

    # Spend guard blocks unknown billing & ledger enforces live call cap
    guard = PaidSpendGuard(allow_paid_providers=False, max_actual_cost_usd=0.0)
    with pytest.raises(NeuroRouteError):
        await guard.check_and_reserve("openrouter", "openai/gpt-oss-20b", "unknown", 0.01)

    ledger = ProviderCallLedger(max_calls=1)
    await ledger.reserve_call("openrouter")
    with pytest.raises(NeuroRouteError):
        await ledger.reserve_call("openrouter")

"""Tests for MockProvider determinism, rate limiter, cache, ledger, spend guard, and health."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, MockScenarioContext, NeuroRouteError
from neuroroute.providers.base import (
    GenerationRequest,
    PaidSpendGuard,
    ProviderCallLedger,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.ratelimit import TokenBucketRateLimiter
from neuroroute.providers.registry import ProviderRegistry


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

"""Quality-hardening regression tests for bounded ResponseCache and live tier identity."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from neuroroute.core.config import load_config
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.registry import ProviderRegistry


def test_response_cache_ttl_expiration_with_injected_clock(tmp_path: Path) -> None:
    now = [1000.0]
    cache = ResponseCache(
        tmp_path / "cache.db",
        enabled=True,
        ttl_s=60.0,
        max_entries=100,
        clock=lambda: now[0],
    )
    msgs = [{"role": "user", "content": "hello"}]
    cache.put(
        "mock",
        "mock-small-v1",
        msgs,
        {"temperature": 0.0},
        "ns1",
        resolved_model_family="mock_gen",
        billing="free",
        text="world",
        tokens_in=5,
        tokens_out=3,
        original_inference_latency_ms=12.0,
        cost_units=0.01,
    )
    hit, _ = cache.get("mock", "mock-small-v1", msgs, {"temperature": 0.0}, "ns1")
    assert hit is not None
    assert hit["text"] == "world"
    assert hit["provider"] == "mock"
    assert hit["resolved_model_id"] == "mock-small-v1"

    # Advance clock past TTL
    now[0] = 1061.0
    expired, _ = cache.get("mock", "mock-small-v1", msgs, {"temperature": 0.0}, "ns1")
    assert expired is None
    assert cache.size() == 0


def test_response_cache_deterministic_lru_eviction(tmp_path: Path) -> None:
    now = [2000.0]
    cache = ResponseCache(
        tmp_path / "lru.db",
        enabled=True,
        ttl_s=3600.0,
        max_entries=2,
        clock=lambda: now[0],
    )
    for idx in range(3):
        now[0] += 10.0
        cache.put(
            "mock",
            "mock-small-v1",
            [{"role": "user", "content": f"q{idx}"}],
            {},
            "default",
            resolved_model_family="mock_gen",
            billing="free",
            text=f"a{idx}",
            tokens_in=1,
            tokens_out=1,
            original_inference_latency_ms=1.0,
            cost_units=0.01,
        )
        if idx == 1:
            # Touch q0 so q1 becomes the least-recently-used entry
            now[0] += 1.0
            hit0, _ = cache.get(
                "mock", "mock-small-v1", [{"role": "user", "content": "q0"}], {}, "default"
            )
            assert hit0 is not None

    assert cache.size() == 2
    # q0 and q2 should remain; q1 should have been deterministically evicted
    h0, _ = cache.get("mock", "mock-small-v1", [{"role": "user", "content": "q0"}], {}, "default")
    h1, _ = cache.get("mock", "mock-small-v1", [{"role": "user", "content": "q1"}], {}, "default")
    h2, _ = cache.get("mock", "mock-small-v1", [{"role": "user", "content": "q2"}], {}, "default")
    assert h0 is not None
    assert h1 is None
    assert h2 is not None


def test_response_cache_concurrent_access_and_namespace_isolation(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "conc.db", enabled=True, ttl_s=600.0, max_entries=50)
    errors: list[Exception] = []

    def worker(wid: int) -> None:
        try:
            for i in range(10):
                msgs = [{"role": "user", "content": f"w{wid}-{i}"}]
                cache.put(
                    "mock",
                    "mock-small-v1",
                    msgs,
                    {},
                    f"ns-{wid}",
                    resolved_model_family="mock_gen",
                    billing="free",
                    text=f"res-{wid}-{i}",
                    tokens_in=2,
                    tokens_out=2,
                    original_inference_latency_ms=1.0,
                    cost_units=0.01,
                )
                hit, _ = cache.get("mock", "mock-small-v1", msgs, {}, f"ns-{wid}")
                assert hit is not None
                # Different namespace must miss
                miss, _ = cache.get("mock", "mock-small-v1", msgs, {}, f"ns-other-{wid}")
                assert miss is None
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert cache.size() <= 50


def test_response_cache_rejects_non_positive_bounds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ttl_s"):
        ResponseCache(tmp_path / "bad1.db", ttl_s=0)
    with pytest.raises(ValueError, match="max_entries"):
        ResponseCache(tmp_path / "bad2.db", max_entries=0)


def test_live_tier_identity_validation_detects_m_l_collision_and_unknown_billing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mock mode must remain valid
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    cfg_mock = load_config()
    reg_mock = ProviderRegistry(cfg_mock)
    rep_mock = reg_mock.validate_live_tier_identity()
    assert rep_mock["provider_mode"] == "mock"
    assert rep_mock["valid"] is True

    # Live mode against current frozen config/models.yaml must fail safely:
    # M and L both map to groq/llama-3.3-70b-versatile, and billing is unknown.
    cfg_live = cfg_mock.model_copy(update={"provider_mode": "live"})
    reg_live = ProviderRegistry(cfg_live)
    rep_live = reg_live.validate_live_tier_identity()
    assert rep_live["provider_mode"] == "live"
    assert rep_live["valid"] is False
    codes = {i["code"] for i in rep_live["issues"]}
    assert "duplicate_generator_tier_model" in codes
    assert "billing_unknown_blocked" in codes

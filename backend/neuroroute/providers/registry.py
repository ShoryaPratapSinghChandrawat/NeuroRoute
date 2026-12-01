"""Provider registry, resilience wrapper, fallback chain, and health reporting."""

from __future__ import annotations

import os
from typing import Any

from neuroroute.core.config import AppConfig, ModelTierConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ActualProviderCost,
    ErrorCode,
    NeuroRouteError,
)
from neuroroute.providers.base import (
    GenerationRequest,
    GenerationResult,
    LLMProvider,
    PaidSpendGuard,
    ProviderCallLedger,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.groq import GroqProvider
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.ratelimit import CircuitBreaker, TokenBucketRateLimiter


class ProviderRegistry:
    """Manages providers, rate limiters, circuit breakers, cache, spend guard, and ledger."""

    def __init__(
        self,
        config: AppConfig,
        *,
        ledger: ProviderCallLedger | None = None,
        cache: ResponseCache | None = None,
        mock_provider: MockProvider | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger or ProviderCallLedger()
        self.spend_guard = PaidSpendGuard(
            allow_paid_providers=config.policy.allow_paid_providers,
            max_actual_cost_usd=config.policy.max_actual_cost_usd,
        )
        cache_path = config.project_root / "backend" / "data" / "cache" / "llm_cache.db"
        self.cache = cache or ResponseCache(cache_path, enabled=config.cache_enabled)

        self.providers: dict[str, LLMProvider] = {
            "mock": mock_provider or MockProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(),
            "gemini": GeminiProvider(),
        }
        self._limiters: dict[str, TokenBucketRateLimiter] = {}
        self._breakers: dict[str, CircuitBreaker] = {}

    def _get_limiter(self, key: str, rpm: int) -> TokenBucketRateLimiter:
        if key not in self._limiters:
            self._limiters[key] = TokenBucketRateLimiter(rpm=rpm)
        return self._limiters[key]

    def _get_breaker(self, key: str) -> CircuitBreaker:
        if key not in self._breakers:
            self._breakers[key] = CircuitBreaker()
        return self._breakers[key]

    def _provider_has_key(self, provider_name: str) -> bool:
        if provider_name == "mock":
            return True
        if provider_name == "groq":
            return bool(os.getenv("GROQ_API_KEY", "").strip())
        if provider_name == "openrouter":
            return bool(os.getenv("OPENROUTER_API_KEY", "").strip())
        if provider_name == "gemini":
            return bool(os.getenv("GEMINI_API_KEY", "").strip())
        return False

    def resolve_tier_config(self, tier: str, *, strict_live: bool = False) -> ModelTierConfig:
        """Resolve the ModelTierConfig for a tier based on provider_mode and feature flags."""
        tier_u = tier.upper()
        if tier_u == "VIS" and not self.config.policy.features.vision:
            raise NeuroRouteError(
                ErrorCode.UNSUPPORTED_MODALITY,
                "Vision modality is disabled in configuration.",
                status_code=400,
            )
        if tier_u == "ASR" and not self.config.policy.features.asr:
            raise NeuroRouteError(
                ErrorCode.UNSUPPORTED_MODALITY,
                "Audio transcription (ASR) modality is disabled in configuration.",
                status_code=400,
            )

        use_mock = self.config.provider_mode == "mock" and not strict_live
        if not use_mock:
            live_cfg = self.config.models.tiers.get(tier_u)
            if live_cfg is not None and self._provider_has_key(live_cfg.provider):
                return live_cfg
            if strict_live:
                raise NeuroRouteError(
                    ErrorCode.RATE_LIMITED,
                    f"Strict LIVE mode: no configured live provider key for tier {tier_u}.",
                    status_code=503,
                )

        mock_cfg = self.config.models.mock_tiers.get(tier_u)
        if mock_cfg is None:
            raise KeyError(f"Unknown tier: {tier_u}")
        return mock_cfg

    def get(self, tier: str, *, strict_live: bool = False) -> tuple[LLMProvider, ModelTierConfig]:
        """Return (provider, tier_config) for the requested tier."""
        cfg = self.resolve_tier_config(tier, strict_live=strict_live)
        return self.providers[cfg.provider], cfg

    async def invoke(
        self,
        tier: str,
        req: GenerationRequest,
        *,
        strict_live: bool = False,
        allow_mock_fallback: bool = True,
    ) -> GenerationResult:
        """Invoke a tier with cache, paid-spend guard, atomic ledger, rate limiter,
        circuit breaker, and fallback chain (Section 3, 12AI, 12AL, 12AD)."""
        cfg = self.resolve_tier_config(tier, strict_live=strict_live)
        candidates: list[ModelTierConfig] = [cfg]

        for fb_name in cfg.fallback_chain:
            fb_cfg = self.config.models.tiers.get(fb_name)
            if fb_cfg is not None:
                candidates.append(fb_cfg)

        if allow_mock_fallback and not strict_live and cfg.provider != "mock":
            mock_fb = self.config.models.mock_tiers.get(tier.upper())
            if mock_fb is not None:
                candidates.append(mock_fb)

        last_err: Exception | None = None
        for idx, cand in enumerate(candidates):
            is_fallback = idx > 0
            provider = self.providers.get(cand.provider)
            if provider is None:
                continue

            # Paid-spend guard BEFORE cache/dispatch for live models
            reserved_usd = await self.spend_guard.check_and_reserve(
                cand.provider, cand.model_id, cand.billing
            )

            params: dict[str, Any] = {
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if req.scenario_context is not None:
                params["scenario_context"] = req.scenario_context.model_dump()
            cached, lookup_ms = self.cache.get(
                cand.provider,
                cand.model_id,
                req.messages,
                params,
                namespace=req.cache_namespace,
            )
            if cached is not None:
                await self.spend_guard.reconcile(reserved_usd, 0.0)
                return GenerationResult(
                    text=cached["text"],
                    tokens_in=cached["tokens_in"],
                    tokens_out=cached["tokens_out"],
                    latency_ms=lookup_ms,
                    original_inference_latency_ms=cached["original_inference_latency_ms"],
                    cache_lookup_latency_ms=lookup_ms,
                    cache_hit=True,
                    provider=cached["provider"],
                    resolved_model_id=cached["resolved_model_id"],
                    resolved_model_family=cached["resolved_model_family"],
                    billing=cached["billing"],
                    actual_provider_cost=ActualProviderCost(amount=0.0, currency="USD"),
                )

            breaker = self._get_breaker(f"{cand.provider}:{cand.model_id}")
            if breaker.is_open():
                await self.spend_guard.reconcile(reserved_usd, 0.0)
                continue

            await self.ledger.reserve_call(cand.provider, is_fallback=is_fallback)
            limiter = self._get_limiter(f"{cand.provider}:{cand.model_id}", cand.rate_limits.rpm)
            await limiter.acquire()

            cand_req = req.model_copy(
                update={
                    "tier": tier.upper(),
                    "model_id": cand.model_id,
                    "family": cand.family,
                    "billing": cand.billing,
                }
            )
            try:
                res = await provider.generate(cand_req)
                breaker.record_success()
                await self.ledger.record_tokens(cand.provider, res.tokens_in, res.tokens_out)
                actual_usd = res.actual_provider_cost.amount if res.actual_provider_cost else 0.0
                await self.spend_guard.reconcile(reserved_usd, actual_usd)

                cost_units = CostMeter.llm_cost_units(res.tokens_in, res.tokens_out, cand)
                self.cache.put(
                    cand.provider,
                    cand.model_id,
                    req.messages,
                    params,
                    req.cache_namespace,
                    resolved_model_family=res.resolved_model_family,
                    billing=res.billing,
                    text=res.text,
                    tokens_in=res.tokens_in,
                    tokens_out=res.tokens_out,
                    original_inference_latency_ms=res.original_inference_latency_ms,
                    cost_units=cost_units,
                )
                return res
            except NeuroRouteError as exc:
                await self.spend_guard.reconcile(reserved_usd, 0.0)
                if exc.code == ErrorCode.PAID_PROVIDER_BLOCKED:
                    raise
                breaker.record_failure()
                last_err = exc
            except Exception as exc:
                await self.spend_guard.reconcile(reserved_usd, 0.0)
                breaker.record_failure()
                last_err = exc

        if isinstance(last_err, NeuroRouteError):
            raise last_err
        raise NeuroRouteError(
            ErrorCode.RATE_LIMITED,
            f"All providers failed for tier {tier}: {last_err}",
            status_code=503,
        )

    async def health_models(self, *, query_live: bool = False) -> dict[str, Any]:
        """Return provider and model health including billing and unknown-billing warnings (AZ)."""
        provider_status: dict[str, str] = {
            "mock": "active" if self.config.provider_mode == "mock" else "standby",
            "groq": "key_configured" if self._provider_has_key("groq") else "no key configured",
            "openrouter": (
                "key_configured" if self._provider_has_key("openrouter") else "no key configured"
            ),
            "gemini": (
                "key_configured" if self._provider_has_key("gemini") else "no key configured"
            ),
        }

        models_info: list[dict[str, Any]] = []
        warnings: list[str] = []
        account_models: dict[str, list[str]] = {}
        account_key_info: dict[str, Any] = {}

        if query_live:
            for prov_name in ("groq", "openrouter", "gemini"):
                if self._provider_has_key(prov_name) and prov_name in self.providers:
                    prov = self.providers[prov_name]
                    if prov_name == "openrouter" and isinstance(prov, OpenRouterProvider):
                        try:
                            account_key_info["openrouter"] = await prov.get_key_info()
                        except Exception:
                            account_key_info["openrouter"] = {"valid": False}
                        try:
                            user_mods = await prov.list_user_models()
                            account_models["openrouter"] = sorted(m["id"] for m in user_mods)
                        except Exception:
                            account_models["openrouter"] = []
                    else:
                        try:
                            account_models[prov_name] = sorted(await prov.list_models())
                        except Exception:
                            account_models[prov_name] = []

        for tier_name, cfg in self.config.models.tiers.items():
            if tier_name == "VIS" and not self.config.policy.features.vision:
                continue
            if tier_name == "ASR" and not self.config.policy.features.asr:
                continue
            has_key = self._provider_has_key(cfg.provider)
            accessible: bool | None = None
            if query_live and has_key:
                live_list = account_models.get(cfg.provider, [])
                accessible = cfg.model_id in live_list

            account_status = (
                "AVAILABLE"
                if accessible is True
                else ("NOT IN ACCOUNT LIST" if accessible is False else "UNCHECKED")
            )
            entry = {
                "tier": tier_name,
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "family": cfg.family,
                "billing": cfg.billing,
                "capabilities": cfg.capabilities,
                "key_configured": has_key,
                "accessible": accessible,
                "account_status": account_status,
                "blocked_by_billing_policy": (
                    cfg.billing in ("paid", "unknown")
                    and not self.config.policy.allow_paid_providers
                ),
            }
            models_info.append(entry)
            if accessible is False:
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) is NOT IN ACCOUNT LIST."
                )
            if cfg.billing == "unknown":
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) has billing=unknown "
                    "and is blocked until verified against provider docs/console."
                )

        # Check M-to-L model tier collision (configured live tiers)
        m_live = self.config.models.tiers.get("M")
        l_live = self.config.models.tiers.get("L")
        if m_live and l_live and m_live.model_id == l_live.model_id:
            warnings.append(
                f"Model tier collision: M and L both resolve to '{m_live.model_id}' "
                f"({m_live.provider}/{m_live.family}); M-to-L escalation is NOT a genuine "
                "model change and final LIVE readiness is blocked until a distinct L model "
                "is approved and verified."
            )

        # Check whether an independent verifier family is currently available
        l_cfg = self.resolve_tier_config("L")
        v_cfg = self.resolve_tier_config("V")
        independent_verifier = l_cfg.family != v_cfg.family

        return {
            "provider_mode": self.config.provider_mode,
            "mock_active": self.config.provider_mode == "mock",
            "providers": provider_status,
            "models": models_info,
            "account_models": account_models,
            "account_key_info": account_key_info,
            "warnings": warnings,
            "independent_verifier_available": independent_verifier,
            "artifact_status": self.config.artifact_status.value,
        }

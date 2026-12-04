"""Provider registry, resilience wrapper, fallback chain, and health reporting."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from neuroroute.core.config import AppConfig, ModelTierConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    ActualProviderCost,
    BillingStatus,
    ErrorCode,
    NeuroRouteError,
)
from neuroroute.providers.base import (
    KNOWN_PAID_MODEL_IDS,
    BillingVerificationEvidence,
    GenerationCapabilityEvidence,
    GenerationRequest,
    GenerationResult,
    LLMProvider,
    PaidSpendGuard,
    PricingVerificationEvidence,
    ProviderCallLedger,
    ProviderTransientError,
    SignedBillingAttestation,
    SignedCapabilityAttestation,
    SignedPricingAttestation,
    TokenBoundKind,
    _tier_has_paid_usd_rates,
    compute_max_request_cost_usd,
    estimate_conservative_input_tokens,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.gemini import GeminiProvider
from neuroroute.providers.groq import GroqProvider
from neuroroute.providers.mock import MockProvider
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.ratelimit import CircuitBreaker, TokenBucketRateLimiter


def _normalize_ledger_path(raw: str | Path, project_root: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = project_root / p
    return p.resolve()


def runtime_spend_ledger_path(
    config: AppConfig,
    *,
    spend_ledger_path: Path | str | None = None,
) -> Path:
    """Resolve one authoritative SQLite ledger path across CLI, app, preflight, and smoke.

    Reconciles all 5 sources:
    - NEUROROUTE_SPEND_LEDGER_PATH
    - NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER
    - config.policy.authoritative_spend_ledger_path
    - config.policy.shared_spend_ledger_path
    - explicit per-call spend_ledger_path (when not None and not ':memory:')

    Fails closed (raises ValueError) if any two configured sources resolve to different paths.
    """
    candidates: dict[str, Path] = {}
    env_lp = os.getenv("NEUROROUTE_SPEND_LEDGER_PATH", "").strip()
    if env_lp:
        candidates["NEUROROUTE_SPEND_LEDGER_PATH"] = _normalize_ledger_path(
            env_lp, config.project_root
        )
    env_auth_lp = os.getenv("NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER", "").strip()
    if env_auth_lp:
        candidates["NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER"] = _normalize_ledger_path(
            env_auth_lp, config.project_root
        )
    if config.policy.authoritative_spend_ledger_path:
        candidates["policy.authoritative_spend_ledger_path"] = _normalize_ledger_path(
            config.policy.authoritative_spend_ledger_path, config.project_root
        )
    if config.policy.shared_spend_ledger_path:
        candidates["policy.shared_spend_ledger_path"] = _normalize_ledger_path(
            config.policy.shared_spend_ledger_path, config.project_root
        )
    if spend_ledger_path is not None and str(spend_ledger_path).strip().lower() != ":memory:":
        candidates["spend_ledger_path"] = _normalize_ledger_path(
            spend_ledger_path, config.project_root
        )

    unique_paths = set(candidates.values())
    if len(unique_paths) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(candidates.items()))
        raise ValueError(f"Conflicting spend ledger path configuration (fail-closed): {detail}")
    if unique_paths:
        return next(iter(unique_paths))
    return (config.project_root / "backend" / "data" / "spend_ledger.db").resolve()


class ProviderRegistry:
    """Manages providers, rate limiters, circuit breakers, cache, spend guard, and ledger."""

    def __init__(
        self,
        config: AppConfig,
        *,
        ledger: ProviderCallLedger | None = None,
        cache: ResponseCache | None = None,
        mock_provider: MockProvider | None = None,
        spend_ledger_path: Path | None = None,
        pricing_trust_roots: dict[str, bytes | str] | None = None,
        capability_trust_roots: dict[str, bytes | str] | None = None,
        billing_trust_roots: dict[str, bytes | str] | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger or ProviderCallLedger()
        cache_path = config.project_root / "backend" / "data" / "cache" / "llm_cache.db"
        self.cache = cache or ResponseCache(cache_path, enabled=config.cache_enabled)
        resolved_ledger_path: Path | None = None
        explicit_ledger = False
        env_lp = os.getenv("NEUROROUTE_SPEND_LEDGER_PATH", "").strip()
        env_auth_lp = os.getenv("NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER", "").strip()
        has_any_configured_ledger = bool(
            env_lp
            or env_auth_lp
            or config.policy.authoritative_spend_ledger_path
            or config.policy.shared_spend_ledger_path
        )
        is_memory = (
            spend_ledger_path is not None and str(spend_ledger_path).strip().lower() == ":memory:"
        )
        if spend_ledger_path is not None and not is_memory:
            resolved_ledger_path = runtime_spend_ledger_path(
                config, spend_ledger_path=spend_ledger_path
            )
            default_runtime_db = (
                config.project_root / "backend" / "data" / "spend_ledger.db"
            ).resolve()
            explicit_ledger = has_any_configured_ledger or (
                resolved_ledger_path != default_runtime_db
            )
        elif has_any_configured_ledger and not is_memory:
            resolved_ledger_path = runtime_spend_ledger_path(config)
            explicit_ledger = True
        elif is_memory:
            resolved_ledger_path = Path(":memory:")
            explicit_ledger = False
        auth_ledger_path: Path | None = None
        if config.policy.authoritative_spend_ledger_path:
            alp = Path(config.policy.authoritative_spend_ledger_path)
            auth_ledger_path = alp if alp.is_absolute() else (config.project_root / alp)
        self._resolved_spend_ledger_path: Path | None = resolved_ledger_path
        self.spend_guard = PaidSpendGuard(
            allow_paid_providers=config.policy.allow_paid_providers,
            max_actual_cost_usd=config.policy.max_actual_cost_usd,
            spend_ledger_path=resolved_ledger_path,
            authoritative_spend_ledger_path=auth_ledger_path,
            expected_ledger_id=config.policy.expected_ledger_id,
            execution_topology=config.policy.execution_topology,
            host_id=config.policy.ledger_host_id,
            shared_ledger_guaranteed=config.policy.shared_ledger_guaranteed,
            pricing_trust_roots=pricing_trust_roots,
            capability_trust_roots=capability_trust_roots,
            billing_trust_roots=billing_trust_roots,
            pricing_max_age_s=config.policy.pricing_max_age_s,
            pricing_max_expiry_horizon_s=config.policy.pricing_max_expiry_horizon_s,
            capability_max_age_s=config.policy.capability_max_age_s,
            capability_max_expiry_horizon_s=config.policy.capability_max_expiry_horizon_s,
            billing_max_age_s=config.policy.operator_billing_max_age_s,
            billing_max_expiry_horizon_s=config.policy.operator_billing_max_expiry_horizon_s,
            explicit_ledger_path=explicit_ledger,
        )

        self.providers: dict[str, LLMProvider] = {
            "mock": mock_provider or MockProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(spend_guard=self.spend_guard),
            "gemini": GeminiProvider(),
        }
        self._limiters: dict[str, TokenBucketRateLimiter] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._last_probe_snapshot: dict[str, Any] | None = None

    def validate_live_tier_identity(self) -> dict[str, Any]:
        """Validate live tier identity and verifier independence without mutating config.

        Returns a structured report with ``valid`` (bool), ``issues`` (list of dicts),
        and per-tier resolved identity metadata. In mock mode, mock tiers are validated
        separately and live-tier collisions are reported only as advisory diagnostics.
        """
        is_mock = self.config.provider_mode == "mock"
        tiers = self.config.models.mock_tiers if is_mock else self.config.models.tiers
        issues: list[dict[str, Any]] = []
        tier_identities: dict[str, dict[str, Any]] = {}

        for tier_name, cfg in tiers.items():
            resolved_family = self._resolve_underlying_family(cfg)
            effective_billing = self._resolve_effective_billing(cfg, tier_name)
            tier_identities[tier_name] = {
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "configured_family": cfg.family,
                "resolved_family": resolved_family,
                "capabilities": list(cfg.capabilities),
                "effective_billing": effective_billing,
                "role": "verifier" if tier_name == "V" else "generator",
            }

        # Distinct generator tiers (S, M, L) must not silently alias identical (provider, model_id)
        gen_tiers = [t for t in ("S", "M", "L") if t in tiers]
        seen_gen: dict[tuple[str, str], str] = {}
        for t in gen_tiers:
            cfg = tiers[t]
            key = (cfg.provider.strip().lower(), cfg.model_id.strip().lower())
            if key in seen_gen:
                issues.append(
                    {
                        "code": "duplicate_generator_tier_model",
                        "severity": "error" if not is_mock else "info",
                        "tiers": [seen_gen[key], t],
                        "provider": cfg.provider,
                        "model_id": cfg.model_id,
                        "message": (
                            f"Generator tiers {seen_gen[key]} and {t} resolve to identical "
                            f"provider/model ({cfg.provider}/{cfg.model_id}); live mode "
                            f"cannot treat identical models as distinct capability tiers."
                        ),
                    }
                )
            else:
                seen_gen[key] = t

        # Verifier independence: V must be distinct from generator tiers by provider or family
        if "V" in tiers:
            v_cfg = tiers["V"]
            v_fam = self._resolve_underlying_family(v_cfg)
            for t in gen_tiers:
                g_cfg = tiers[t]
                g_fam = self._resolve_underlying_family(g_cfg)
                if (
                    v_cfg.provider.strip().lower() == g_cfg.provider.strip().lower()
                    and v_fam == g_fam
                ):
                    issues.append(
                        {
                            "code": "verifier_not_independent",
                            "severity": "error" if not is_mock else "warning",
                            "tiers": [t, "V"],
                            "provider": v_cfg.provider,
                            "resolved_family": v_fam,
                            "message": (
                                f"Verifier tier V ({v_cfg.provider}/{v_cfg.model_id}) shares "
                                f"provider and family ({v_fam}) with generator tier {t}."
                            ),
                        }
                    )

        # In live mode, unknown billing must remain explicitly blocked
        if not is_mock:
            for tier_name, ident in tier_identities.items():
                if ident["effective_billing"] == "unknown":
                    issues.append(
                        {
                            "code": "billing_unknown_blocked",
                            "severity": "error",
                            "tiers": [tier_name],
                            "provider": ident["provider"],
                            "model_id": ident["model_id"],
                            "message": (
                                f"Live tier {tier_name} ({ident['provider']}/{ident['model_id']}) "
                                f"has billing=unknown and remains BLOCKED until verified."
                            ),
                        }
                    )

        has_errors = any(i["severity"] == "error" for i in issues)
        return {
            "provider_mode": self.config.provider_mode,
            "valid": not has_errors,
            "tier_identities": tier_identities,
            "issues": issues,
        }

    @staticmethod
    def _resolve_underlying_family(tier_cfg: ModelTierConfig) -> str:
        """Infer underlying model family from model_id, not merely configured family label."""
        mid = tier_cfg.model_id.strip().lower().split(":", 1)[0]
        known_markers = (
            ("gpt-oss", "gpt-oss"),
            ("llama", "llama"),
            ("qwen", "qwen"),
            ("gemini", "gemini"),
            ("claude", "claude"),
            ("deepseek", "deepseek"),
            ("mistral", "mistral"),
            ("mixtral", "mistral"),
            ("gemma", "gemma"),
        )
        for marker, fam in known_markers:
            if marker in mid:
                return fam
        return mid.split("/")[-1] or tier_cfg.family.strip().lower()

    def record_billing_verification(self, evidence: BillingVerificationEvidence) -> None:
        """Record independently sourced billing eligibility evidence for a live model."""
        self.spend_guard.record_billing_verification(evidence)

    def record_billing_attestation(
        self,
        attestation: SignedBillingAttestation,
        *,
        expected_tier: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Verify and persist cryptographically signed operator FREE billing attestation."""
        self.spend_guard.record_billing_attestation(
            attestation, expected_tier=expected_tier, now=now
        )

    def _resolve_effective_billing(self, cand: ModelTierConfig, cand_tier: str) -> BillingStatus:
        """Resolve effective runtime billing classification, keeping paid always disabled."""
        if cand.provider == "mock":
            return "free"
        if cand.billing == "paid" or _tier_has_paid_usd_rates(cand):
            return "paid"
        if cand.model_id.strip().lower() in KNOWN_PAID_MODEL_IDS:
            return "paid"
        if cand.billing == "free":
            return "free"
        ver = self.spend_guard.get_billing_verification(
            cand.provider, cand.model_id, tier=cand_tier
        )
        if ver.get("verified") and ver.get("verified_billing") == "free":
            return "free"
        return cand.billing

    def record_pricing_verification(self, evidence: PricingVerificationEvidence) -> None:
        """Reject unauthenticated PricingVerificationEvidence (signed attestation required)."""
        self.spend_guard.record_pricing_verification(evidence)

    def record_pricing_attestation(self, attestation: SignedPricingAttestation) -> None:
        """Verify and persist cryptographically signed USD pricing attestation."""
        self.spend_guard.record_pricing_attestation(attestation)

    def record_generation_capability(self, evidence: GenerationCapabilityEvidence) -> None:
        """Reject unauthenticated GenerationCapabilityEvidence (signed attestation required)."""
        self.spend_guard.record_generation_capability(evidence)

    def record_generation_capability_attestation(
        self, attestation: SignedCapabilityAttestation, *, now: datetime | None = None
    ) -> None:
        """Verify and persist cryptographically signed generation capability attestation."""
        self.spend_guard.record_generation_capability_attestation(attestation, now=now)

    async def _prepare_candidate_dispatch(
        self,
        provider: LLMProvider,
        cand: ModelTierConfig,
        cand_req: GenerationRequest,
        *,
        cand_tier: str | None = None,
    ) -> tuple[float, TokenBoundKind]:
        eff_billing = cand_req.billing
        if cand.provider == "mock" or eff_billing == "free":
            await self.spend_guard.check_policy(
                cand.provider,
                cand.model_id,
                eff_billing,
                estimated_cost_usd=0.0,
                tier=cand_tier,
            )
            return 0.0, "exact_provider_count"
        await self.spend_guard.check_pre_count_policy(
            cand.provider, cand.model_id, eff_billing, tier=cand_tier
        )
        count_fn = getattr(provider, "count_input_tokens", None)
        token_bound = await count_fn(cand_req) if callable(count_fn) else None
        pricing_ev = self.spend_guard.get_pricing_evidence_model(cand.provider, cand.model_id)
        est_usd = compute_max_request_cost_usd(
            cand,
            cand_req,
            pricing_evidence=pricing_ev,
            pricing_trust_roots=self.spend_guard._pricing_trust_roots,
            token_count_result=token_bound,
            max_age_s=self.spend_guard.pricing_max_age_s,
            max_expiry_horizon_s=self.spend_guard.pricing_max_expiry_horizon_s,
        )
        assert token_bound is not None
        return est_usd, token_bound.bound_kind

    async def _enforce_free_quota(
        self,
        provider: LLMProvider,
        cand: ModelTierConfig,
        cand_req: GenerationRequest,
        *,
        cand_tier: str | None = None,
    ) -> int:
        if cand.provider == "mock" or cand_req.billing != "free":
            return 0
        ver = self.spend_guard.get_billing_verification(
            cand.provider, cand.model_id, tier=cand_tier
        )
        tpm_limit = ver.get("free_tpm_limit")
        est_tokens: int | None = None
        has_unbounded_images = False
        if tpm_limit is not None:
            est_res = estimate_conservative_input_tokens(
                cand_req.messages,
                model_id=cand_req.model_id,
                provider=cand.provider,
                tools=cand_req.tools,
                tool_choice=cand_req.tool_choice,
                image_b64=cand_req.image_b64,
            )
            in_tokens = est_res.tokens
            has_unbounded_images = est_res.image_count > 0
            count_fn = getattr(provider, "count_input_tokens", None)
            if callable(count_fn):
                exact = await count_fn(cand_req)
                if (
                    exact is not None
                    and exact.bound_kind in ("exact_provider_count", "proven_upper_bound")
                    and exact.request_digest_sha256 == est_res.request_digest_sha256
                ):
                    in_tokens = exact.tokens
                    has_unbounded_images = has_unbounded_images and not exact.image_tokens_bounded
            eff_r = (
                cand_req.max_reasoning_tokens
                if cand_req.max_reasoning_tokens is not None
                else cand.max_reasoning_tokens
            )
            est_tokens = in_tokens + int(cand_req.max_tokens) + max(0, int(eff_r or 0))
        await self.spend_guard.check_and_consume_free_quota(
            cand.provider,
            cand.model_id,
            rpm_limit=ver.get("free_rpm_limit"),
            rpd_limit=ver.get("free_rpd_limit"),
            tpm_limit=tpm_limit,
            estimated_tokens=est_tokens,
            has_unbounded_images=has_unbounded_images,
        )
        return int(est_tokens or 0)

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
        candidates: list[tuple[str, ModelTierConfig]] = [(tier.upper(), cfg)]

        for fb_name in cfg.fallback_chain:
            fb_cfg = self.config.models.tiers.get(fb_name)
            if fb_cfg is not None:
                candidates.append((fb_name.upper(), fb_cfg))

        if allow_mock_fallback and not strict_live and cfg.provider != "mock":
            mock_fb = self.config.models.mock_tiers.get(tier.upper())
            if mock_fb is not None:
                candidates.append((tier.upper(), mock_fb))

        last_err: Exception | None = None
        for idx, (cand_tier, cand) in enumerate(candidates):
            is_fallback = idx > 0
            provider = self.providers.get(cand.provider)
            if provider is None:
                continue

            eff_billing = self._resolve_effective_billing(cand, cand_tier)
            eff_reasoning = (
                req.max_reasoning_tokens
                if req.max_reasoning_tokens is not None
                else (cand.max_reasoning_tokens if eff_billing == "paid" else None)
            )
            cand_req = req.model_copy(
                update={
                    "tier": cand_tier,
                    "model_id": cand.model_id,
                    "family": cand.family,
                    "billing": eff_billing,
                    "max_reasoning_tokens": eff_reasoning,
                }
            )
            est_usd, bound_kind = await self._prepare_candidate_dispatch(
                provider, cand, cand_req, cand_tier=cand_tier
            )

            # Paid-spend guard check before cache lookup (never serves blocked live tiers)
            await self.spend_guard.check_policy(
                cand.provider,
                cand.model_id,
                eff_billing,
                estimated_cost_usd=est_usd,
                tier=cand_tier,
                token_bound_kind=bound_kind,
            )

            params: dict[str, Any] = {
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if req.tools is not None:
                params["tools"] = req.tools
            if req.tool_choice is not None:
                params["tool_choice"] = req.tool_choice
            if req.image_b64 is not None:
                params["image_sha256"] = hashlib.sha256(req.image_b64.encode("utf-8")).hexdigest()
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
                continue

            limiter = self._get_limiter(f"{cand.provider}:{cand.model_id}", cand.rate_limits.rpm)
            max_attempts = 1 if cand.provider == "mock" else 3
            gen_once = getattr(provider, "generate_once", None)

            for attempt in range(max_attempts):
                is_retry = attempt > 0
                reservation = await self.spend_guard.check_and_reserve(
                    cand.provider,
                    cand.model_id,
                    eff_billing,
                    estimated_cost_usd=est_usd,
                    tier=cand_tier,
                    token_bound_kind=bound_kind,
                )
                res_id = reservation.reservation_id
                call_dispatched = False
                reconciled = False
                reserved_free_tokens = 0
                try:
                    reserved_free_tokens = await self._enforce_free_quota(
                        provider, cand, cand_req, cand_tier=cand_tier
                    )
                    await self.ledger.reserve_call(
                        cand.provider, is_retry=is_retry, is_fallback=is_fallback
                    )
                    await limiter.acquire()
                except BaseException:
                    reconciled = True
                    await self.spend_guard.reconcile(
                        res_id,
                        0.0,
                        billing=eff_billing,
                        call_dispatched=False,
                        provider=cand.provider,
                        model_id=cand.model_id,
                    )
                    raise

                try:
                    await self.spend_guard.mark_dispatched(res_id)
                    call_dispatched = True
                    if callable(gen_once):
                        res = await gen_once(cand_req)
                    else:
                        res = await provider.generate(cand_req)
                    breaker.record_success()
                    await self.ledger.record_tokens(cand.provider, res.tokens_in, res.tokens_out)
                    if eff_billing == "free" and reserved_free_tokens > 0:
                        await self.spend_guard.reconcile_free_actual_tokens(
                            cand.provider,
                            cand.model_id,
                            reserved_tokens=reserved_free_tokens,
                            actual_tokens=int(res.tokens_in) + int(res.tokens_out),
                        )
                    actual_usd = (
                        res.actual_provider_cost.amount
                        if res.actual_provider_cost is not None
                        else None
                    )
                    reconciled = True
                    await self.spend_guard.reconcile(
                        res_id,
                        actual_usd,
                        billing=eff_billing,
                        call_dispatched=True,
                        provider=cand.provider,
                        model_id=cand.model_id,
                    )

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
                except ProviderTransientError as exc:
                    if not reconciled:
                        reconciled = True
                        await self.spend_guard.reconcile(
                            res_id,
                            None,
                            billing=eff_billing,
                            call_dispatched=call_dispatched,
                            provider=cand.provider,
                            model_id=cand.model_id,
                        )
                    last_err = NeuroRouteError(
                        ErrorCode.RATE_LIMITED,
                        f"{cand.provider} transient failure: {exc}",
                        status_code=503,
                    )
                    if attempt + 1 < max_attempts:
                        backoff = min(4.0, 0.2 * (2**attempt)) + random.uniform(0.0, 0.1)
                        await asyncio.sleep(backoff)
                        continue
                    breaker.record_failure()
                except NeuroRouteError as exc:
                    if not reconciled:
                        reconciled = True
                        await self.spend_guard.reconcile(
                            res_id,
                            None,
                            billing=eff_billing,
                            call_dispatched=call_dispatched,
                            provider=cand.provider,
                            model_id=cand.model_id,
                        )
                    if exc.code in (ErrorCode.PAID_PROVIDER_BLOCKED, ErrorCode.BUDGET_EXHAUSTED):
                        raise
                    breaker.record_failure()
                    last_err = exc
                    break
                except Exception as exc:
                    if not reconciled:
                        reconciled = True
                        await self.spend_guard.reconcile(
                            res_id,
                            None,
                            billing=eff_billing,
                            call_dispatched=call_dispatched,
                            provider=cand.provider,
                            model_id=cand.model_id,
                        )
                    breaker.record_failure()
                    last_err = exc
                    break
                except BaseException:
                    if not reconciled:
                        reconciled = True
                        await self.spend_guard.reconcile(
                            res_id,
                            None,
                            billing=eff_billing,
                            call_dispatched=call_dispatched,
                            provider=cand.provider,
                            model_id=cand.model_id,
                        )
                    raise

        if isinstance(last_err, NeuroRouteError):
            raise last_err
        raise NeuroRouteError(
            ErrorCode.RATE_LIMITED,
            f"All providers failed for tier {tier}: {last_err}",
            status_code=503,
        )

    async def stream_generate(
        self,
        tier: str,
        req: GenerationRequest,
        *,
        strict_live: bool = False,
        allow_mock_fallback: bool = True,
    ) -> AsyncIterator[str]:
        """Guarded streaming dispatch enforcing spend bounds, ledger, limiter, and fallback."""
        cfg = self.resolve_tier_config(tier, strict_live=strict_live)
        candidates: list[tuple[str, ModelTierConfig]] = [(tier.upper(), cfg)]

        for fb_name in cfg.fallback_chain:
            fb_cfg = self.config.models.tiers.get(fb_name)
            if fb_cfg is not None:
                candidates.append((fb_name.upper(), fb_cfg))

        if allow_mock_fallback and not strict_live and cfg.provider != "mock":
            mock_fb = self.config.models.mock_tiers.get(tier.upper())
            if mock_fb is not None:
                candidates.append((tier.upper(), mock_fb))

        last_err: Exception | None = None
        for idx, (cand_tier, cand) in enumerate(candidates):
            is_fallback = idx > 0
            provider = self.providers.get(cand.provider)
            if provider is None:
                continue

            eff_billing = self._resolve_effective_billing(cand, cand_tier)
            eff_reasoning = (
                req.max_reasoning_tokens
                if req.max_reasoning_tokens is not None
                else (cand.max_reasoning_tokens if eff_billing == "paid" else None)
            )
            cand_req = req.model_copy(
                update={
                    "tier": cand_tier,
                    "model_id": cand.model_id,
                    "family": cand.family,
                    "billing": eff_billing,
                    "max_reasoning_tokens": eff_reasoning,
                }
            )
            est_usd, bound_kind = await self._prepare_candidate_dispatch(
                provider, cand, cand_req, cand_tier=cand_tier
            )
            breaker = self._get_breaker(f"{cand.provider}:{cand.model_id}")
            if breaker.is_open():
                continue

            limiter = self._get_limiter(f"{cand.provider}:{cand.model_id}", cand.rate_limits.rpm)
            reservation = await self.spend_guard.check_and_reserve(
                cand.provider,
                cand.model_id,
                eff_billing,
                estimated_cost_usd=est_usd,
                tier=cand_tier,
                token_bound_kind=bound_kind,
            )
            res_id = reservation.reservation_id
            call_dispatched = False
            reconciled = False
            yielded_any = False
            try:
                await self._enforce_free_quota(provider, cand, cand_req, cand_tier=cand_tier)
                await self.ledger.reserve_call(
                    cand.provider, is_retry=False, is_fallback=is_fallback
                )
                await limiter.acquire()
                await self.spend_guard.mark_dispatched(res_id)
                call_dispatched = True
                raw_stream = getattr(provider, "_stream_generate_raw", None)
                if callable(raw_stream):
                    async for chunk in raw_stream(cand_req):
                        yielded_any = True
                        yield chunk
                else:
                    res = await provider.generate(cand_req)
                    if res.text:
                        yielded_any = True
                        yield res.text
                breaker.record_success()
            except NeuroRouteError as exc:
                last_err = exc
                if not reconciled:
                    reconciled = True
                    await self.spend_guard.reconcile(
                        res_id,
                        None if call_dispatched else 0.0,
                        billing=eff_billing,
                        call_dispatched=call_dispatched,
                        provider=cand.provider,
                        model_id=cand.model_id,
                    )
                if exc.code in (ErrorCode.PAID_PROVIDER_BLOCKED, ErrorCode.BUDGET_EXHAUSTED):
                    raise
                breaker.record_failure()
                if yielded_any:
                    raise
                continue
            except Exception as exc:
                last_err = exc
                if not reconciled:
                    reconciled = True
                    await self.spend_guard.reconcile(
                        res_id,
                        None if call_dispatched else 0.0,
                        billing=eff_billing,
                        call_dispatched=call_dispatched,
                        provider=cand.provider,
                        model_id=cand.model_id,
                    )
                breaker.record_failure()
                if yielded_any:
                    raise
                continue
            finally:
                if not reconciled:
                    reconciled = True
                    await self.spend_guard.reconcile(
                        res_id,
                        None if call_dispatched else 0.0,
                        billing=eff_billing,
                        call_dispatched=call_dispatched,
                        provider=cand.provider,
                        model_id=cand.model_id,
                    )

            # Reconcile outside provider try/except so reconciliation failures are NEVER
            # swallowed by fallback logic (DB still retains dispatched=1 + reserved_usd).
            if not reconciled:
                reconciled = True
                await self.spend_guard.reconcile(
                    res_id,
                    None,
                    billing=eff_billing,
                    call_dispatched=True,
                    provider=cand.provider,
                    model_id=cand.model_id,
                )
            return

        if isinstance(last_err, NeuroRouteError):
            raise last_err
        raise NeuroRouteError(
            ErrorCode.RATE_LIMITED,
            f"All providers failed streaming for tier {tier}: {last_err}",
            status_code=503,
        )

    async def health_models(
        self,
        *,
        query_live: bool = False,
        probe_ttl_s: float = 300.0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return separated provider, billing, probe TTL, family independence, and health states."""
        cur_now = now or datetime.now(UTC)
        ttl_s = max(1.0, float(probe_ttl_s))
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
        provider_probe_ok: dict[str, bool] = {}
        probe_timestamp: datetime | None = None
        probe_expiry: datetime | None = None
        probe_expired = False

        if query_live:
            for prov_name in ("groq", "openrouter", "gemini"):
                if self._provider_has_key(prov_name) and prov_name in self.providers:
                    prov = self.providers[prov_name]
                    if prov_name == "openrouter" and isinstance(prov, OpenRouterProvider):
                        key_ok = True
                        try:
                            account_key_info["openrouter"] = await prov.get_key_info()
                            if not account_key_info["openrouter"].get("valid", True):
                                key_ok = False
                        except Exception:
                            account_key_info["openrouter"] = {"valid": False}
                            key_ok = False
                        try:
                            user_mods = await prov.list_user_models()
                            account_models["openrouter"] = sorted(m["id"] for m in user_mods)
                            provider_probe_ok["openrouter"] = key_ok
                        except Exception:
                            account_models["openrouter"] = []
                            provider_probe_ok["openrouter"] = False
                    else:
                        try:
                            account_models[prov_name] = sorted(await prov.list_models())
                            provider_probe_ok[prov_name] = True
                        except Exception:
                            account_models[prov_name] = []
                            provider_probe_ok[prov_name] = False
            probe_timestamp = cur_now
            probe_expiry = cur_now + timedelta(seconds=ttl_s)
            self._last_probe_snapshot = {
                "timestamp": probe_timestamp,
                "expiry": probe_expiry,
                "account_models": account_models,
                "account_key_info": account_key_info,
                "provider_probe_ok": provider_probe_ok,
            }
        elif self._last_probe_snapshot is not None:
            snap = self._last_probe_snapshot
            probe_timestamp = snap["timestamp"]
            probe_expiry = snap["expiry"]
            if probe_expiry <= cur_now:
                probe_expired = True
            else:
                account_models = dict(snap["account_models"])
                account_key_info = dict(snap["account_key_info"])
                provider_probe_ok = dict(snap["provider_probe_ok"])

        active_probe_valid = (probe_timestamp is not None) and (not probe_expired)

        for tier_name, cfg in self.config.models.tiers.items():
            if tier_name == "VIS" and not self.config.policy.features.vision:
                continue
            if tier_name == "ASR" and not self.config.policy.features.asr:
                continue
            has_key = self._provider_has_key(cfg.provider)
            prov_ok = bool(provider_probe_ok.get(cfg.provider, False))
            accessible: bool | None = None
            if active_probe_valid and has_key and prov_ok:
                live_list = account_models.get(cfg.provider, [])
                accessible = cfg.model_id in live_list

            account_status = (
                "AVAILABLE"
                if accessible is True
                else ("NOT IN ACCOUNT LIST" if accessible is False else "UNCHECKED")
            )
            accessibility_status = (
                "accessible"
                if accessible is True
                else (
                    "not_accessible"
                    if accessible is False
                    else ("expired" if probe_expired else "unverified")
                )
            )
            b_ver_info = self.spend_guard.get_billing_verification(
                cfg.provider, cfg.model_id, tier=tier_name, now=cur_now
            )
            op_attested_free = bool(
                b_ver_info.get("verified")
                and b_ver_info.get("operator_attested_free")
                and b_ver_info.get("verified_billing") == "free"
            )
            op_attest_valid = bool(b_ver_info.get("operator_attestation_valid"))
            prov_billing_indep = bool(
                b_ver_info.get("verified")
                and b_ver_info.get("provider_billing_independently_verified")
            )
            if (
                cfg.billing == "paid"
                or _tier_has_paid_usd_rates(cfg)
                or cfg.model_id.strip().lower() in KNOWN_PAID_MODEL_IDS
            ):
                billing_verified = False
                billing_policy_eligible = False
                billing_classification = "paid_disabled"
            elif cfg.billing == "free":
                billing_verified = bool(
                    b_ver_info.get("verified") and b_ver_info.get("verified_billing") == "free"
                )
                billing_policy_eligible = billing_verified
                billing_classification = str(
                    b_ver_info.get("billing_classification") or "unverified"
                )
            else:
                if op_attested_free:
                    billing_verified = True
                    billing_policy_eligible = True
                    billing_classification = "operator_attested_free"
                elif prov_billing_indep and b_ver_info.get("verified_billing") == "free":
                    billing_verified = True
                    billing_policy_eligible = True
                    billing_classification = "provider_verified_free"
                else:
                    billing_verified = False
                    billing_policy_eligible = False
                    billing_classification = str(
                        b_ver_info.get("billing_classification") or "unverified"
                    )

            gen_cap_info = self.spend_guard.get_generation_capability(
                cfg.provider, cfg.model_id, now=cur_now
            )
            gen_cap_verified = bool(gen_cap_info.get("verified"))
            gen_cap_status = str(gen_cap_info.get("status") or "unverified")
            list_probe_ok = bool(active_probe_valid and prov_ok)

            operational_tier_available = bool(
                has_key
                and list_probe_ok
                and accessible is True
                and gen_cap_verified
                and billing_verified
                and billing_policy_eligible
            )
            entry = {
                "tier": tier_name,
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "family": cfg.family,
                "resolved_underlying_family": self._resolve_underlying_family(cfg),
                "billing": cfg.billing,
                "billing_status_configured": cfg.billing,
                "billing_classification": billing_classification,
                "capabilities": cfg.capabilities,
                "configured": True,
                "key_configured": has_key,
                "credential_configured": has_key,
                "accessible": accessible,
                "model_accessible": accessible,
                "account_model_list_accessible": accessible,
                "accessibility_status": accessibility_status,
                "account_list_status": accessibility_status,
                "account_status": account_status,
                "billing_verified": billing_verified,
                "operator_attested_free": op_attested_free,
                "operator_attestation_valid": op_attest_valid,
                "operator_attestation_key_id": (
                    b_ver_info.get("key_id") if op_attested_free else None
                ),
                "operator_attestation_source_note": (
                    b_ver_info.get("source_note") if op_attested_free else None
                ),
                "operator_attestation_expiry": (
                    b_ver_info.get("expires_at") if op_attested_free else None
                ),
                "provider_billing_independently_verified": prov_billing_indep,
                "billing_eligibility_independently_verified": prov_billing_indep,
                "billing_verification_source": b_ver_info.get("source"),
                "billing_policy_eligible": billing_policy_eligible,
                "blocked_by_billing_policy": not billing_policy_eligible,
                "model_list_probe_success": list_probe_ok,
                "generation_capability_verified": gen_cap_verified,
                "generation_capability_status": gen_cap_status,
                "generation_capability_source": gen_cap_info.get("source"),
                "operational_probe_success": bool(list_probe_ok and gen_cap_verified),
                "operational_available": operational_tier_available,
            }
            models_info.append(entry)
            if accessible is False:
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) is NOT IN ACCOUNT LIST."
                )
            if cfg.billing == "paid":
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) is marked billing=paid; "
                    "paid dispatch is disabled in this release (paid_dispatch_not_supported)."
                )
            elif cfg.billing == "unknown" and not billing_verified:
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) has billing=unknown "
                    "and is blocked until verified via `neuroroute attest billing`."
                )
            elif cfg.billing == "free" and not billing_verified:
                warnings.append(
                    f"Tier {tier_name} ({cfg.provider}/{cfg.model_id}) has billing=free in YAML "
                    "without valid free billing verification/attestation."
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

        by_tier_entry = {e["tier"]: e for e in models_info}
        live_l = self.config.models.tiers.get("L")
        live_v = self.config.models.tiers.get("V")
        l_entry = by_tier_entry.get("L")
        v_entry = by_tier_entry.get("V")
        configured_ok = bool(live_l is not None and live_v is not None)

        live_reasons: list[str] = []
        if live_l is None or l_entry is None:
            live_reasons.append("live tier L is not configured")
        if live_v is None or v_entry is None:
            live_reasons.append("live tier V is not configured")

        cred_ok = bool(
            l_entry and v_entry and l_entry["key_configured"] and v_entry["key_configured"]
        )
        if not cred_ok:
            if l_entry and not l_entry["key_configured"]:
                live_reasons.append(f"missing API key for tier L ({l_entry['provider']})")
            if v_entry and not v_entry["key_configured"]:
                live_reasons.append(f"missing API key for tier V ({v_entry['provider']})")

        list_probe_success = bool(
            active_probe_valid
            and cred_ok
            and l_entry
            and v_entry
            and l_entry["model_list_probe_success"]
            and v_entry["model_list_probe_success"]
        )
        if probe_expired:
            live_reasons.append("model list probe expired")
        elif not active_probe_valid:
            live_reasons.append("model list probe has not been run (query_live=False)")
        elif cred_ok and not list_probe_success:
            live_reasons.append("account model list probe failed")

        if not list_probe_success:
            live_accessible: bool | None = None
            access_status = "expired" if probe_expired else "unverified"
        else:
            l_acc = l_entry["account_model_list_accessible"] is True if l_entry else False
            v_acc = v_entry["account_model_list_accessible"] is True if v_entry else False
            live_accessible = l_acc and v_acc
            access_status = "accessible" if live_accessible else "not_accessible"
            if l_entry and not l_acc:
                live_reasons.append(f"tier L model {l_entry['model_id']} not accessible in account")
            if v_entry and not v_acc:
                live_reasons.append(f"tier V model {v_entry['model_id']} not accessible in account")

        l_gen_ok = bool(l_entry and l_entry["generation_capability_verified"])
        v_gen_ok = bool(v_entry and v_entry["generation_capability_verified"])
        live_gen_cap_verified = bool(l_gen_ok and v_gen_ok)
        cap_statuses = [
            e["generation_capability_status"] for e in (l_entry, v_entry) if e is not None
        ]
        if "denied_or_unsupported" in cap_statuses:
            live_gen_cap_status = "denied_or_unsupported"
        elif "expired" in cap_statuses:
            live_gen_cap_status = "expired"
        elif l_entry and v_entry and live_gen_cap_verified:
            live_gen_cap_status = "verified"
        else:
            live_gen_cap_status = "unverified"
        if l_entry and not l_gen_ok:
            live_reasons.append(
                f"tier L generation capability {l_entry['generation_capability_status']}"
            )
        if v_entry and not v_gen_ok:
            live_reasons.append(
                f"tier V generation capability {v_entry['generation_capability_status']}"
            )

        probe_success = bool(list_probe_success and live_gen_cap_verified)

        live_billing_verified = bool(
            l_entry and v_entry and l_entry["billing_verified"] and v_entry["billing_verified"]
        )
        live_operator_attested_free = bool(
            l_entry
            and v_entry
            and l_entry["operator_attested_free"]
            and v_entry["operator_attested_free"]
        )
        live_operator_attestation_valid = bool(
            l_entry
            and v_entry
            and l_entry["operator_attestation_valid"]
            and v_entry["operator_attestation_valid"]
        )
        live_prov_billing_indep = bool(
            l_entry
            and v_entry
            and l_entry["provider_billing_independently_verified"]
            and v_entry["provider_billing_independently_verified"]
        )
        if self.config.provider_mode != "mock" and self.spend_guard._local_operator_key_error:
            live_reasons.append(self.spend_guard._local_operator_key_error)
        if l_entry and not l_entry["billing_verified"]:
            live_reasons.append(f"tier L billing='{l_entry['billing']}' lacks verified billing")
        if v_entry and not v_entry["billing_verified"]:
            live_reasons.append(f"tier V billing='{v_entry['billing']}' lacks verified billing")

        live_billing_eligible = bool(
            l_entry
            and v_entry
            and l_entry["billing_policy_eligible"]
            and v_entry["billing_policy_eligible"]
        )
        if l_entry and not l_entry["billing_policy_eligible"]:
            live_reasons.append("tier L is ineligible under billing verification/policy")
        if v_entry and not v_entry["billing_policy_eligible"]:
            live_reasons.append("tier V is ineligible under billing verification/policy")

        # Resolved underlying family independence incl. fallback chains (never trust YAML labels)
        gen_cands: list[ModelTierConfig] = []
        ver_cands: list[ModelTierConfig] = []
        if live_l is not None:
            gen_cands.append(live_l)
            gen_cands.extend(
                self.config.models.tiers[fb]
                for fb in live_l.fallback_chain
                if fb in self.config.models.tiers
            )
        if live_v is not None:
            ver_cands.append(live_v)
            ver_cands.extend(
                self.config.models.tiers[fb]
                for fb in live_v.fallback_chain
                if fb in self.config.models.tiers
            )
        gen_fams = {self._resolve_underlying_family(c) for c in gen_cands}
        ver_fams = {self._resolve_underlying_family(c) for c in ver_cands}
        live_families_indep = bool(
            configured_ok and gen_fams and ver_fams and gen_fams.isdisjoint(ver_fams)
        )
        if configured_ok and not live_families_indep:
            overlap = sorted(gen_fams & ver_fams)
            live_reasons.append(
                "resolved generator/verifier underlying families (incl. fallbacks) overlap: "
                f"{overlap}"
            )

        operational_available = bool(
            configured_ok
            and cred_ok
            and list_probe_success
            and (not probe_expired)
            and live_accessible is True
            and live_gen_cap_verified
            and live_billing_verified
            and live_billing_eligible
            and live_families_indep
        )

        # Strict F7: mock simulation is reported separately; independent_verifier_available
        # NEVER claims live independence in mock mode or when any live condition is missing.
        simulated_verifier_available = False
        if self.config.provider_mode == "mock":
            m_l_cfg = self.config.models.mock_tiers.get("L")
            m_v_cfg = self.config.models.mock_tiers.get("V")
            simulated_verifier_available = bool(
                m_l_cfg is not None and m_v_cfg is not None and m_l_cfg.family != m_v_cfg.family
            )
            live_reasons.append("running in mock provider_mode (simulated verifier only)")

        independent_verifier = operational_available

        verifier_status = {
            "mode": "mock" if self.config.provider_mode == "mock" else "live",
            "configured": configured_ok,
            "credential_configured": cred_ok,
            "account_model_list_accessible": live_accessible,
            "model_accessible": live_accessible,
            "model_accessibility_status": access_status,
            "model_list_probe_success": list_probe_success,
            "generation_capability_verified": live_gen_cap_verified,
            "generation_capability_status": live_gen_cap_status,
            "billing_status_configured": {
                "L": live_l.billing if live_l else None,
                "V": live_v.billing if live_v else None,
            },
            "billing_verified": live_billing_verified,
            "operator_attested_free": live_operator_attested_free,
            "operator_attestation_valid": live_operator_attestation_valid,
            "operator_attestation_key_status": self.spend_guard._local_operator_key_status,
            "provider_billing_independently_verified": live_prov_billing_indep,
            "billing_eligibility_independently_verified": live_prov_billing_indep,
            "billing_trust_level": (
                "provider_verified_free"
                if live_prov_billing_indep
                else ("operator_attested_free" if live_operator_attested_free else "unverified")
            ),
            "provider_certified": bool(live_prov_billing_indep),
            "attestation_trust_note": (
                "Local operator HMAC attestation only; NOT independently certified by provider."
                if (live_operator_attested_free and not live_prov_billing_indep)
                else None
            ),
            "billing_policy_eligible": live_billing_eligible,
            "families_independent": live_families_indep,
            "generator_verifier_families_independent": live_families_indep,
            "resolved_generator_families": sorted(gen_fams),
            "resolved_verifier_families": sorted(ver_fams),
            "operational_probe_success": probe_success,
            "operational_probe_timestamp": probe_timestamp.isoformat() if probe_timestamp else None,
            "operational_probe_expiry": probe_expiry.isoformat() if probe_expiry else None,
            "operational_probe_expired": probe_expired,
            "operational_available": operational_available,
            "mock_simulated_verifier": simulated_verifier_available,
            "mock_verifier_available": simulated_verifier_available,
            "simulated_verifier_available": simulated_verifier_available,
            "live_independent_verifier_available": operational_available,
            "reasons": live_reasons,
        }

        return {
            "provider_mode": self.config.provider_mode,
            "mock_active": self.config.provider_mode == "mock",
            "providers": provider_status,
            "models": models_info,
            "account_models": account_models,
            "account_key_info": account_key_info,
            "warnings": warnings,
            "independent_verifier_available": independent_verifier,
            "simulated_verifier_available": simulated_verifier_available,
            "verifier_status": verifier_status,
            "spend_ledger": {
                "path": str(getattr(self.spend_guard, "ledger_path", None) or ":memory:"),
                "ledger_id": getattr(self.spend_guard, "ledger_id", None),
            },
            "artifact_status": self.config.artifact_status.value,
        }

"""Provider interfaces, atomic call ledger (12AL), and paid-spend guard (12AI, AZ)."""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neuroroute.core.config import ModelTierConfig

from pydantic import BaseModel, Field

from neuroroute.core.schemas import (
    ActualProviderCost,
    BillingStatus,
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    ProviderUsage,
)


class ProviderTransientError(Exception):
    """Transient 429/5xx/network error eligible for bounded retry."""


class GenerationRequest(BaseModel):
    """Normalized request to an LLMProvider."""

    messages: list[dict[str, Any]]
    tier: str = "S"
    model_id: str = ""
    family: str = "unknown"
    billing: BillingStatus = "unknown"
    temperature: float = 0.2
    max_tokens: int = 512
    image_b64: str | None = None
    cache_namespace: str = "default"
    is_verifier: bool = False
    scenario_context: MockScenarioContext | None = None


class GenerationResult(BaseModel):
    """Normalized response from an LLMProvider (Section 3, 12AD)."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    original_inference_latency_ms: float = 0.0
    cache_lookup_latency_ms: float = 0.0
    cache_hit: bool = False
    logprobs: list[float] | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
    provider: str = "mock"
    resolved_model_id: str = ""
    resolved_model_family: str = ""
    billing: BillingStatus = "free"
    actual_provider_cost: ActualProviderCost | None = None
    model_revision: str | None = None


class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    name: str = "base"
    supports_vision: bool = False
    supports_logprobs: bool = False

    @abstractmethod
    async def generate(self, req: GenerationRequest) -> GenerationResult:
        """Execute a generation request."""

    async def list_models(self) -> list[str]:
        """Return model IDs accessible to this provider's credentials."""
        return []


def compute_max_request_cost_usd(
    tier_cfg: ModelTierConfig,
    req: GenerationRequest,
) -> float:
    """Compute a conservative upper-bound USD request cost before provider dispatch.

    - Mock / billing='free' -> 0.0
    - billing='unknown' -> blocked fail-closed (PAID_PROVIDER_BLOCKED)
    - billing='paid' -> requires explicit non-negative finite USD unit prices (> 0 total);
      otherwise raises PAID_PROVIDER_BLOCKED.
    """
    if tier_cfg.provider == "mock" or tier_cfg.billing == "free":
        return 0.0

    if tier_cfg.billing != "paid":
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Model '{tier_cfg.model_id}' on provider '{tier_cfg.provider}' has "
                f"billing='{tier_cfg.billing}' and cannot be price-bounded fail-safely."
            ),
            status_code=403,
        )

    usd_in = tier_cfg.usd_per_1k_in
    usd_out = tier_cfg.usd_per_1k_out
    usd_img = tier_cfg.usd_per_image if tier_cfg.usd_per_image is not None else 0.0
    if (
        usd_in is None
        or usd_out is None
        or not math.isfinite(usd_in)
        or not math.isfinite(usd_out)
        or not math.isfinite(usd_img)
        or usd_in < 0.0
        or usd_out < 0.0
        or usd_img < 0.0
    ):
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' is missing valid "
                "USD pricing bounds (usd_per_1k_in / usd_per_1k_out)."
            ),
            status_code=403,
        )

    msg_chars = sum(len(str(m.get("content", ""))) + 32 for m in req.messages)
    est_in_tokens = max(msg_chars // 2 + 64, 64)
    if req.image_b64 and usd_img == 0.0:
        est_in_tokens += 2048
    if tier_cfg.max_input_tokens is not None and tier_cfg.max_input_tokens > 0:
        est_in_tokens = max(est_in_tokens, 64)
    max_out_tokens = max(int(req.max_tokens), 1)
    raw_cost = (
        (est_in_tokens / 1000.0) * usd_in
        + (max_out_tokens / 1000.0) * usd_out
        + (usd_img if req.image_b64 else 0.0)
    )
    conservative = round(raw_cost * 1.20, 8)
    if not math.isfinite(conservative) or conservative <= 0.0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid model '{tier_cfg.model_id}' produced non-positive upper-bound USD estimate "
                f"({conservative}); blocking fail-closed."
            ),
            status_code=403,
        )
    return conservative


class PaidSpendGuard:
    """Blocks billable or unknown-billing live models unless explicitly enabled (12AI, AZ)."""

    def __init__(
        self,
        allow_paid_providers: bool = False,
        max_actual_cost_usd: float = 0.0,
    ) -> None:
        self.allow_paid_providers = allow_paid_providers
        self.max_actual_cost_usd = max(0.0, float(max_actual_cost_usd))
        self._lock = asyncio.Lock()
        self._reserved_usd: float = 0.0
        self._spent_usd: float = 0.0
        self._breached: bool = False
        self._breach_reason: str | None = None
        self.audit_events: list[dict[str, Any]] = []

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    @property
    def reserved_usd(self) -> float:
        return self._reserved_usd

    @property
    def is_breached(self) -> bool:
        return self._breached

    @property
    def breach_reason(self) -> str | None:
        return self._breach_reason

    def _validate_paid_request(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None,
    ) -> float:
        if provider == "mock" or billing == "free":
            return 0.0

        if billing != "paid":
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                    "and is blocked even when allow_paid_providers=true."
                ),
                status_code=403,
            )

        if not self.allow_paid_providers or self.max_actual_cost_usd <= 0.0:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                    "and is blocked. Enable allow_paid_providers with nonzero max_actual_cost_usd."
                ),
                status_code=403,
            )

        if self._breached:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Paid spend cap previously breached ({self._breach_reason}); "
                    "blocking further paid calls."
                ),
                status_code=403,
            )

        if (
            estimated_cost_usd is None
            or not math.isfinite(estimated_cost_usd)
            or estimated_cost_usd <= 0.0
        ):
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Paid model '{model_id}' on provider '{provider}' missing positive "
                    "conservative upper-bound USD estimate."
                ),
                status_code=403,
            )
        return float(estimated_cost_usd)

    async def check_policy(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None = None,
    ) -> float:
        """Validate billing policy and available spend headroom without reserving."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd)
        if est == 0.0:
            return 0.0
        async with self._lock:
            if self._breached:
                raise NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED,
                    f"Paid spend cap previously breached ({self._breach_reason}).",
                    status_code=403,
                )
            if self._spent_usd + self._reserved_usd + est > self.max_actual_cost_usd:
                raise NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED,
                    (
                        f"Spend cap exceeded: max_actual_cost_usd={self.max_actual_cost_usd}, "
                        f"spent={self._spent_usd:.6f}, reserved={self._reserved_usd:.6f}"
                    ),
                    status_code=403,
                )
            return est

    async def check_and_reserve(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None = None,
    ) -> float:
        """Verify billing policy and atomically reserve spend before dispatch."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd)
        if est == 0.0:
            return 0.0

        async with self._lock:
            if self._breached:
                raise NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED,
                    f"Paid spend cap previously breached ({self._breach_reason}).",
                    status_code=403,
                )
            if self._spent_usd + self._reserved_usd + est > self.max_actual_cost_usd:
                raise NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED,
                    (
                        f"Spend cap exceeded: max_actual_cost_usd={self.max_actual_cost_usd}, "
                        f"spent={self._spent_usd:.6f}, reserved={self._reserved_usd:.6f}"
                    ),
                    status_code=403,
                )
            self._reserved_usd += est
            return est

    async def reconcile(
        self,
        reserved_usd: float,
        actual_usd: float | None = None,
        *,
        billing: BillingStatus = "paid",
        call_dispatched: bool = True,
        provider: str = "",
        model_id: str = "",
    ) -> None:
        """Conservatively reconcile a prior reservation against actual provider spend."""
        async with self._lock:
            res = max(float(reserved_usd), 0.0)
            self._reserved_usd = max(0.0, self._reserved_usd - res)

            if res == 0.0 and (actual_usd is None or actual_usd <= 0.0):
                return

            if not call_dispatched:
                return

            if actual_usd is not None and math.isfinite(actual_usd) and actual_usd >= 0.0:
                charge = float(actual_usd)
            else:
                # Dispatched paid call missing actual cost (failure, cancel, or unpriced API)
                # must NOT be released to $0.00; retain full conservative reservation as spent.
                charge = res
                if billing == "paid" and res > 0.0:
                    self.audit_events.append(
                        {
                            "event": "missing_actual_cost_charged_reserved",
                            "provider": provider,
                            "model_id": model_id,
                            "charged_usd": res,
                        }
                    )

            self._spent_usd += charge
            if res > 0.0 and charge > res:
                self._breached = True
                self._breach_reason = (
                    f"actual cost ${charge:.6f} exceeded reserved upper bound ${res:.6f}"
                )
                self.audit_events.append(
                    {
                        "event": "actual_exceeded_reserved",
                        "provider": provider,
                        "model_id": model_id,
                        "reserved_usd": res,
                        "actual_usd": charge,
                    }
                )
            elif self._spent_usd > self.max_actual_cost_usd:
                self._breached = True
                self._breach_reason = (
                    f"spent ${self._spent_usd:.6f} > "
                    f"max_actual_cost_usd ${self.max_actual_cost_usd:.6f}"
                )
                self.audit_events.append(
                    {
                        "event": "spend_cap_breached",
                        "provider": provider,
                        "model_id": model_id,
                        "spent_usd": self._spent_usd,
                        "max_actual_cost_usd": self.max_actual_cost_usd,
                    }
                )


class ProviderCallLedger:
    """Shared atomic provider-request ledger (12AL).

    Reserves every outbound call (initial, retry, fallback) atomically before dispatch.
    """

    def __init__(self, max_calls: int | None = None) -> None:
        self.max_calls = max_calls
        self._lock = asyncio.Lock()
        self._total_reserved: int = 0
        self._usage: dict[str, ProviderUsage] = defaultdict(ProviderUsage)

    async def reserve_call(
        self,
        provider: str,
        *,
        is_retry: bool = False,
        is_fallback: bool = False,
    ) -> None:
        """Atomically reserve one provider call before dispatch."""
        async with self._lock:
            if self.max_calls is not None and self._total_reserved >= self.max_calls:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"Provider call ledger cap reached ({self.max_calls} calls).",
                    status_code=429,
                )
            self._total_reserved += 1
            u = self._usage[provider]
            u.requests += 1
            if is_retry:
                u.retries += 1
            if is_fallback:
                u.fallbacks += 1

    async def record_tokens(self, provider: str, tokens_in: int, tokens_out: int) -> None:
        """Record token usage for a completed call."""
        async with self._lock:
            u = self._usage[provider]
            u.tokens_in += max(tokens_in, 0)
            u.tokens_out += max(tokens_out, 0)

    def snapshot(self) -> dict[str, ProviderUsage]:
        """Return a copy of per-provider usage counters."""
        return {k: v.model_copy(deep=True) for k, v in self._usage.items()}

    @property
    def total_calls(self) -> int:
        return self._total_reserved

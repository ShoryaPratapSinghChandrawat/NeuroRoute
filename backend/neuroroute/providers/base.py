"""Provider interfaces, atomic call ledger (12AL), and paid-spend guard (12AI, AZ)."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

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


class PaidSpendGuard:
    """Blocks billable or unknown-billing live models unless explicitly enabled (12AI, AZ)."""

    def __init__(
        self,
        allow_paid_providers: bool = False,
        max_actual_cost_usd: float = 0.0,
    ) -> None:
        self.allow_paid_providers = allow_paid_providers
        self.max_actual_cost_usd = max(0.0, max_actual_cost_usd)
        self._lock = asyncio.Lock()
        self._reserved_usd: float = 0.0
        self._spent_usd: float = 0.0

    async def check_and_reserve(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float = 0.01,
    ) -> float:
        """Verify billing policy and atomically reserve spend before dispatch.

        Mock provider / mock models are always billing=free and never blocked.
        """
        if provider == "mock":
            return 0.0

        if billing == "free":
            return 0.0

        # billing is 'paid' or 'unknown' (unknown treated as paid/blocked)
        if not self.allow_paid_providers or self.max_actual_cost_usd <= 0.0:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                    "and is blocked. Set billing: free after verifying provider docs/console, "
                    "or explicitly enable allow_paid_providers with a nonzero max_actual_cost_usd."
                ),
                status_code=403,
            )

        async with self._lock:
            est = max(estimated_cost_usd, 0.0)
            if self._spent_usd + self._reserved_usd + est > self.max_actual_cost_usd:
                raise NeuroRouteError(
                    ErrorCode.PAID_PROVIDER_BLOCKED,
                    (
                        f"Spend cap exceeded: max_actual_cost_usd={self.max_actual_cost_usd}, "
                        f"spent={self._spent_usd:.4f}, reserved={self._reserved_usd:.4f}"
                    ),
                    status_code=403,
                )
            self._reserved_usd += est
            return est

    async def reconcile(self, reserved_usd: float, actual_usd: float) -> None:
        """Reconcile a prior reservation against actual provider spend."""
        async with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - max(reserved_usd, 0.0))
            self._spent_usd += max(actual_usd, 0.0)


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

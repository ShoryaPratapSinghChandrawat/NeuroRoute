"""OpenRouterProvider using official OpenAI-compatible API (https://openrouter.ai/api/v1)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from neuroroute.core.schemas import ActualProviderCost, ErrorCode, NeuroRouteError
from neuroroute.providers.base import (
    GenerationRequest,
    GenerationResult,
    LLMProvider,
    PaidSpendGuard,
    ProviderTransientError,
    TokenBoundKind,
    compute_max_request_cost_usd,
    estimate_conservative_input_tokens,
)

if TYPE_CHECKING:
    from neuroroute.core.config import ModelTierConfig


def classify_openrouter_pricing(pricing: dict[str, Any] | None) -> str:
    """Classify OpenRouter model pricing dict into 'free', 'paid', or 'unknown'.

    NOTE: This is informational only and must NEVER auto-set billing: free in models.yaml.
    """
    if not isinstance(pricing, dict):
        return "unknown"
    prompt_raw = pricing.get("prompt")
    comp_raw = pricing.get("completion")
    if prompt_raw is None or comp_raw is None:
        return "unknown"
    try:
        p_val = float(prompt_raw)
        c_val = float(comp_raw)
    except (TypeError, ValueError):
        return "unknown"
    if p_val < 0 or c_val < 0:
        return "unknown"
    if p_val == 0.0 and c_val == 0.0:
        return "free"
    return "paid"


class OpenRouterProvider(LLMProvider):
    """OpenRouter OpenAI-compatible chat completions provider."""

    name = "openrouter"
    supports_vision = True
    supports_logprobs = False
    base_url = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        spend_guard: PaidSpendGuard | None = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.timeout_s = timeout_s
        self._transport = transport
        # Fail-closed guard when stream_generate is called directly without ProviderRegistry
        self._spend_guard = spend_guard or PaidSpendGuard(
            allow_paid_providers=False,
            max_actual_cost_usd=0.0,
        )

    @property
    def spend_guard(self) -> PaidSpendGuard:
        return self._spend_guard

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "NeuroRoute",
        }

    def _client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": self.timeout_s}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code == 401:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OpenRouter authentication failed (401). Check OPENROUTER_API_KEY.",
                status_code=401,
            )
        if resp.status_code == 402:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                "OpenRouter insufficient credits / payment required (402).",
                status_code=402,
            )
        if resp.status_code == 403:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OpenRouter access forbidden (403).",
                status_code=403,
            )
        if resp.status_code == 404:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OpenRouter model or endpoint not found (404).",
                status_code=404,
            )
        if resp.status_code == 429:
            raise ProviderTransientError("OpenRouter rate limit (429)")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"OpenRouter server error ({resp.status_code})")
        if resp.status_code >= 400:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"OpenRouter request rejected ({resp.status_code}).",
                status_code=resp.status_code,
            )

    async def list_models(self) -> list[str]:
        """List global OpenRouter model catalogue (does NOT prove account entitlement)."""
        if not self.is_configured:
            return []
        try:
            async with self._client() as client:
                resp = await client.get(f"{self.base_url}/models", headers=self._headers())
                self._raise_for_status(resp)
                data = resp.json()
        except NeuroRouteError:
            raise
        except ProviderTransientError as exc:
            raise NeuroRouteError(ErrorCode.RATE_LIMITED, str(exc), status_code=503) from exc
        except httpx.HTTPError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"OpenRouter model listing failed ({type(exc).__name__}).",
                status_code=503,
            ) from exc
        return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]

    async def list_user_models(self) -> list[dict[str, Any]]:
        """List models available after account preferences/guardrails (GET /models/user)."""
        if not self.is_configured:
            return []
        try:
            async with self._client() as client:
                resp = await client.get(f"{self.base_url}/models/user", headers=self._headers())
                self._raise_for_status(resp)
                data = resp.json()
        except NeuroRouteError:
            raise
        except ProviderTransientError as exc:
            raise NeuroRouteError(ErrorCode.RATE_LIMITED, str(exc), status_code=503) from exc
        except httpx.HTTPError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"OpenRouter account model listing failed ({type(exc).__name__}).",
                status_code=503,
            ) from exc
        out: list[dict[str, Any]] = []
        for m in data.get("data", []):
            if not isinstance(m, dict) or "id" not in m:
                continue
            pricing = m.get("pricing") if isinstance(m.get("pricing"), dict) else None
            out.append(
                {
                    "id": m["id"],
                    "pricing": pricing,
                    "pricing_class": classify_openrouter_pricing(pricing),
                }
            )
        return out

    async def get_key_info(self) -> dict[str, Any]:
        """Inspect API key validity, usage, and remaining limits (GET /key). Never returns key."""
        if not self.is_configured:
            return {"valid": False, "reason": "OPENROUTER_API_KEY not configured"}
        try:
            async with self._client() as client:
                resp = await client.get(f"{self.base_url}/key", headers=self._headers())
                if resp.status_code == 401:
                    return {"valid": False, "reason": "invalid_api_key"}
                self._raise_for_status(resp)
                payload = resp.json().get("data", {})
            return {
                "valid": True,
                "usage": payload.get("usage"),
                "limit": payload.get("limit"),
                "limit_remaining": payload.get("limit_remaining"),
                "is_free_tier": payload.get("is_free_tier"),
            }
        except (NeuroRouteError, ProviderTransientError) as exc:
            return {"valid": False, "reason": str(exc)}
        except httpx.HTTPError as exc:
            return {"valid": False, "reason": f"Network error ({type(exc).__name__})"}

    async def _post_chat_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with self._client() as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ProviderTransientError(
                f"OpenRouter network error ({type(exc).__name__})"
            ) from exc
        self._raise_for_status(resp)
        return resp.json()

    @retry(
        retry=retry_if_exception_type(ProviderTransientError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.2, max=4.0),
        reraise=True,
    )
    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_chat_once(payload)

    def _parse_response(
        self, req: GenerationRequest, data: dict[str, Any], elapsed_ms: float
    ) -> GenerationResult:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        # Never expose separate reasoning field in user-facing answer
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0) or 0)
        comp_tokens = int(usage.get("completion_tokens", 0) or 0)
        comp_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = int(comp_details.get("reasoning_tokens", 0) or 0)
        # Ensure reasoning tokens are included in tokens_out accounting
        tokens_out = max(comp_tokens, reasoning_tokens)
        resolved_model = data.get("model") or req.model_id

        actual_cost: ActualProviderCost | None = None
        if usage.get("cost") is not None:
            try:
                actual_cost = ActualProviderCost(amount=float(usage["cost"]), currency="USD")
            except (TypeError, ValueError):
                actual_cost = None

        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            original_inference_latency_ms=elapsed_ms,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            raw=data,
            provider="openrouter",
            resolved_model_id=resolved_model,
            resolved_model_family=req.family,
            billing=req.billing,
            actual_provider_cost=actual_cost,
            model_revision=data.get("system_fingerprint"),
        )

    def _build_payload(self, req: GenerationRequest, *, stream: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": req.model_id,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if req.max_reasoning_tokens is not None:
            payload["reasoning"] = {"max_tokens": req.max_reasoning_tokens}
        if req.tools is not None:
            payload["tools"] = req.tools
        if req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice
        if stream:
            payload["stream"] = True
        return payload

    async def generate_once(self, req: GenerationRequest) -> GenerationResult:
        """Execute one generation attempt (raises ProviderTransientError on 429/5xx)."""
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OPENROUTER_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req, stream=False)
        t0 = time.perf_counter()
        data = await self._post_chat_once(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OPENROUTER_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req, stream=False)
        t0 = time.perf_counter()
        try:
            data = await self._post_chat(payload)
        except ProviderTransientError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"OpenRouter transient failure after retries: {exc}",
                status_code=503,
            ) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

    async def _stream_generate_raw(self, req: GenerationRequest) -> AsyncIterator[str]:
        """Raw SSE stream (caller must hold PaidSpendGuard reservation and ledger slot)."""
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "OPENROUTER_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req, stream=True)
        async with self._client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                self._raise_for_status(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[len("data:") :].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    chunk = json.loads(raw)
                    delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield content

    async def stream_generate(
        self,
        req: GenerationRequest,
        *,
        tier_config: ModelTierConfig | None = None,
    ) -> AsyncIterator[str]:
        """Guarded streaming entry point (blocks paid/unknown without policy & bounds)."""
        est_usd: float | None
        bound_kind: TokenBoundKind = "conservative_estimate"
        if req.billing == "free":
            est_usd = 0.0
            bound_kind = "exact_provider_count"
        elif req.billing == "paid" and tier_config is not None:
            await self._spend_guard.check_pre_count_policy(
                "openrouter", req.model_id, req.billing, tier=req.tier or None
            )
            token_bound = await self.count_input_tokens(req)
            pricing_ev = self._spend_guard.get_pricing_evidence_model("openrouter", req.model_id)
            est_usd = compute_max_request_cost_usd(
                tier_config,
                req,
                pricing_evidence=pricing_ev,
                pricing_trust_roots=self._spend_guard._pricing_trust_roots,
                token_count_result=token_bound,
                max_age_s=self._spend_guard.pricing_max_age_s,
                max_expiry_horizon_s=self._spend_guard.pricing_max_expiry_horizon_s,
            )
            assert token_bound is not None
            bound_kind = token_bound.bound_kind
        else:
            est_usd = None

        reservation = await self._spend_guard.check_and_reserve(
            "openrouter",
            req.model_id,
            req.billing,
            estimated_cost_usd=est_usd,
            tier=req.tier or None,
            token_bound_kind=bound_kind,
        )
        call_dispatched = False
        reconciled = False
        try:
            if req.billing == "free":
                ver = self._spend_guard.get_billing_verification(
                    "openrouter", req.model_id, tier=req.tier or None
                )
                tpm_limit = ver.get("free_tpm_limit")
                est_tokens: int | None = None
                has_unbounded_images = False
                if tpm_limit is not None:
                    est_res = estimate_conservative_input_tokens(
                        req.messages,
                        model_id=req.model_id,
                        provider="openrouter",
                        tools=req.tools,
                        tool_choice=req.tool_choice,
                        image_b64=req.image_b64,
                    )
                    has_unbounded_images = est_res.image_count > 0
                    eff_r = (
                        req.max_reasoning_tokens
                        if req.max_reasoning_tokens is not None
                        else (tier_config.max_reasoning_tokens if tier_config else 0)
                    )
                    est_tokens = (
                        est_res.tokens + int(req.max_tokens) + max(0, int(eff_r or 0))
                    )
                await self._spend_guard.check_and_consume_free_quota(
                    "openrouter",
                    req.model_id,
                    rpm_limit=ver.get("free_rpm_limit"),
                    rpd_limit=ver.get("free_rpd_limit"),
                    tpm_limit=tpm_limit,
                    estimated_tokens=est_tokens,
                    has_unbounded_images=has_unbounded_images,
                )
            await self._spend_guard.mark_dispatched(reservation.reservation_id)
            call_dispatched = True
            async for chunk in self._stream_generate_raw(req):
                yield chunk
        finally:
            if not reconciled:
                reconciled = True
                await self._spend_guard.reconcile(
                    reservation.reservation_id,
                    None if call_dispatched else 0.0,
                    billing=req.billing,
                    call_dispatched=call_dispatched,
                    provider="openrouter",
                    model_id=req.model_id,
                )

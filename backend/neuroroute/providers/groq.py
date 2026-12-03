"""GroqProvider using httpx.AsyncClient and bounded retries (Section 3, 12H)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.providers.base import (
    GenerationRequest,
    GenerationResult,
    LLMProvider,
    ProviderTransientError,
)


class GroqProvider(LLMProvider):
    """Groq OpenAI-compatible chat completions provider."""

    name = "groq"
    supports_vision = False
    supports_logprobs = False
    base_url = "https://api.groq.com/openai/v1"

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.timeout_s = timeout_s
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": self.timeout_s}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code == 401:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "Groq authentication failed (401). Check GROQ_API_KEY.",
                status_code=401,
            )
        if resp.status_code == 402:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                "Groq billing / payment required (402).",
                status_code=402,
            )
        if resp.status_code == 403:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "Groq access forbidden (403).",
                status_code=403,
            )
        if resp.status_code == 404:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "Groq model or endpoint not found (404).",
                status_code=404,
            )
        if resp.status_code == 429:
            body_text = resp.text.lower()
            if "daily" in body_text or "rpd" in body_text or "tpd" in body_text:
                raise NeuroRouteError(
                    ErrorCode.RATE_LIMITED,
                    "Groq daily quota exhausted.",
                    status_code=429,
                )
            raise ProviderTransientError("Groq per-minute rate limit (429)")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"Groq server error ({resp.status_code})")
        if resp.status_code >= 400:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"Groq request rejected ({resp.status_code}).",
                status_code=resp.status_code,
            )

    async def list_models(self) -> list[str]:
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
                f"Groq model listing failed ({type(exc).__name__}).",
                status_code=503,
            ) from exc
        return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]

    async def _post_chat_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with self._client() as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(json_body=True),
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ProviderTransientError(f"Groq network error ({type(exc).__name__})") from exc
        self._raise_for_status(resp)
        return resp.json()

    @retry(
        retry=retry_if_exception_type(ProviderTransientError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=6.0),
        reraise=True,
    )
    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_chat_once(payload)

    def _parse_response(
        self, req: GenerationRequest, data: dict[str, Any], elapsed_ms: float
    ) -> GenerationResult:
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content", "") or ""
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0) or 0)
        tokens_out = int(usage.get("completion_tokens", 0) or 0)
        resolved_model = data.get("model") or req.model_id

        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            original_inference_latency_ms=elapsed_ms,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            raw=data,
            provider="groq",
            resolved_model_id=resolved_model,
            resolved_model_family=req.family,
            billing=req.billing,
            actual_provider_cost=None,
            model_revision=data.get("system_fingerprint"),
        )

    def _build_payload(self, req: GenerationRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": req.model_id,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        if req.max_reasoning_tokens is not None:
            payload["max_completion_tokens"] = req.max_tokens + req.max_reasoning_tokens
        if req.tools is not None:
            payload["tools"] = req.tools
        if req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice
        return payload

    async def generate_once(self, req: GenerationRequest) -> GenerationResult:
        """Execute one generation attempt (raises ProviderTransientError on 429/5xx)."""
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GROQ_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req)
        t0 = time.perf_counter()
        data = await self._post_chat_once(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GROQ_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req)
        t0 = time.perf_counter()
        try:
            data = await self._post_chat(payload)
        except ProviderTransientError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"Groq transient failure after retries: {exc}",
                status_code=503,
            ) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

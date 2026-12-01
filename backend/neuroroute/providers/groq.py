"""GroqProvider using httpx.AsyncClient and tenacity retries (Section 3, 12H)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.providers.base import GenerationRequest, GenerationResult, LLMProvider


class _TransientGroqError(Exception):
    """Transient 429/5xx error eligible for bounded retry."""


class GroqProvider(LLMProvider):
    """Groq OpenAI-compatible chat completions provider."""

    name = "groq"
    supports_vision = False
    supports_logprobs = False
    base_url = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: str | None = None, timeout_s: float = 30.0) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.timeout_s = timeout_s

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def list_models(self) -> list[str]:
        if not self.is_configured:
            return []
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.get(f"{self.base_url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]

    @retry(
        retry=retry_if_exception_type(_TransientGroqError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=6.0),
        reraise=True,
    )
    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
        if resp.status_code == 429:
            body_text = resp.text.lower()
            if "daily" in body_text or "rpd" in body_text or "tpd" in body_text:
                raise NeuroRouteError(
                    ErrorCode.RATE_LIMITED,
                    "Groq daily quota exhausted.",
                    status_code=429,
                )
            raise _TransientGroqError("Groq per-minute rate limit (429)")
        if resp.status_code >= 500:
            raise _TransientGroqError(f"Groq server error ({resp.status_code})")
        resp.raise_for_status()
        return resp.json()

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GROQ_API_KEY is not configured.",
                status_code=503,
            )
        payload = {
            "model": req.model_id,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        t0 = time.perf_counter()
        data = await self._post_chat(payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        choice = data.get("choices", [{}])[0]
        text = choice.get("message", {}).get("content", "") or ""
        usage = data.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        resolved_model = data.get("model", req.model_id)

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

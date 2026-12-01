"""GeminiProvider using httpx.AsyncClient and tenacity retries (Section 3, 12H)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.providers.base import GenerationRequest, GenerationResult, LLMProvider


class _TransientGeminiError(Exception):
    """Transient 429/5xx error eligible for bounded retry."""


class GeminiProvider(LLMProvider):
    """Google Gemini Generative Language REST API provider."""

    name = "gemini"
    supports_vision = True
    supports_logprobs = False
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str | None = None, timeout_s: float = 30.0) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.timeout_s = timeout_s

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def list_models(self) -> list[str]:
        if not self.is_configured:
            return []
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.get(
                f"{self.base_url}/models",
                params={"key": self.api_key},
            )
            resp.raise_for_status()
            data = resp.json()
        models: list[str] = []
        for m in data.get("models", []):
            name = m.get("name", "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name:
                models.append(name)
        return models

    @retry(
        retry=retry_if_exception_type(_TransientGeminiError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=6.0),
        reraise=True,
    )
    async def _post_generate(self, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/models/{model_id}:generateContent"
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(url, params={"key": self.api_key}, json=payload)
        if resp.status_code == 429:
            body_text = resp.text.lower()
            if "daily" in body_text or "quota" in body_text:
                raise NeuroRouteError(
                    ErrorCode.RATE_LIMITED,
                    "Gemini quota exhausted.",
                    status_code=429,
                )
            raise _TransientGeminiError("Gemini transient 429")
        if resp.status_code >= 500:
            raise _TransientGeminiError(f"Gemini server error ({resp.status_code})")
        resp.raise_for_status()
        return resp.json()

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GEMINI_API_KEY is not configured.",
                status_code=503,
            )

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in req.messages:
            role = msg.get("role", "user")
            content = str(msg.get("content", ""))
            if role == "system":
                system_parts.append(content)
            else:
                g_role = "model" if role == "assistant" else "user"
                parts: list[dict[str, Any]] = [{"text": content}]
                if g_role == "user" and req.image_b64:
                    parts.append(
                        {"inline_data": {"mime_type": "image/png", "data": req.image_b64}}
                    )
                contents.append({"role": g_role, "parts": parts})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": req.temperature,
                "maxOutputTokens": req.max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        t0 = time.perf_counter()
        data = await self._post_generate(req.model_id, payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        candidates = data.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))

        usage = data.get("usageMetadata", {})
        tokens_in = int(usage.get("promptTokenCount", 0))
        tokens_out = int(usage.get("candidatesTokenCount", 0))

        return GenerationResult(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            original_inference_latency_ms=elapsed_ms,
            cache_lookup_latency_ms=0.0,
            cache_hit=False,
            raw=data,
            provider="gemini",
            resolved_model_id=req.model_id,
            resolved_model_family=req.family,
            billing=req.billing,
            actual_provider_cost=None,
            model_revision=data.get("modelVersion"),
        )

"""GeminiProvider using header auth, httpx.AsyncClient, and bounded retries (Section 3, 12H)."""

from __future__ import annotations

import asyncio
import base64
import binascii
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
    TokenBoundResult,
    compute_request_digest,
)


def _detect_image_mime_and_b64(raw_b64: str) -> tuple[str, str]:
    """Strip optional data-URI prefix and infer MIME type from header or magic bytes."""
    mime = "image/png"
    payload = raw_b64.strip()
    if "," in payload and payload.lower().startswith("data:"):
        header, payload = payload.split(",", 1)
        semi = header.find(";")
        if semi > 5:
            mime = header[5:semi].strip().lower() or mime
    try:
        head = base64.b64decode(payload[:64], validate=False)
        if head.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif head.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif head.startswith((b"GIF87a", b"GIF89a")):
            mime = "image/gif"
        elif head.startswith(b"RIFF") and head[8:12] == b"WEBP":
            mime = "image/webp"
    except (binascii.Error, ValueError):
        pass
    return mime, payload


class GeminiProvider(LLMProvider):
    """Google Gemini Generative Language REST API provider."""

    name = "gemini"
    supports_vision = True
    supports_logprobs = False
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.timeout_s = timeout_s
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {"x-goog-api-key": self.api_key}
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
                "Gemini authentication failed (401). Check GEMINI_API_KEY.",
                status_code=401,
            )
        if resp.status_code == 402:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                "Gemini payment required / billing limit reached (402).",
                status_code=402,
            )
        if resp.status_code == 403:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "Gemini access forbidden (403).",
                status_code=403,
            )
        if resp.status_code == 404:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "Gemini model or endpoint not found (404).",
                status_code=404,
            )
        if resp.status_code == 429:
            body_text = resp.text.lower()
            if "daily" in body_text or "quota" in body_text:
                raise NeuroRouteError(
                    ErrorCode.RATE_LIMITED,
                    "Gemini quota exhausted.",
                    status_code=429,
                )
            raise ProviderTransientError("Gemini transient 429")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"Gemini server error ({resp.status_code})")
        if resp.status_code >= 400:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"Gemini request rejected ({resp.status_code}).",
                status_code=resp.status_code,
            )

    async def list_models(self) -> list[str]:
        if not self.is_configured:
            return []
        try:
            async with self._client() as client:
                resp = await client.get(
                    f"{self.base_url}/models",
                    headers=self._headers(),
                )
                self._raise_for_status(resp)
                data = resp.json()
        except NeuroRouteError:
            raise
        except ProviderTransientError as exc:
            raise NeuroRouteError(ErrorCode.RATE_LIMITED, str(exc), status_code=503) from exc
        except httpx.HTTPError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"Gemini model listing failed ({type(exc).__name__}).",
                status_code=503,
            ) from exc
        models: list[str] = []
        for m in data.get("models", []):
            name = m.get("name", "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name:
                models.append(name)
        return models

    async def _post_generate_once(self, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/models/{model_id}:generateContent"
        try:
            async with self._client() as client:
                resp = await client.post(url, headers=self._headers(json_body=True), json=payload)
        except httpx.HTTPError as exc:
            raise ProviderTransientError(f"Gemini network error ({type(exc).__name__})") from exc
        self._raise_for_status(resp)
        return resp.json()

    @retry(
        retry=retry_if_exception_type(ProviderTransientError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=6.0),
        reraise=True,
    )
    async def _post_generate(self, model_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_generate_once(model_id, payload)

    def _build_payload(self, req: GenerationRequest) -> dict[str, Any]:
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
                    mime, clean_b64 = _detect_image_mime_and_b64(req.image_b64)
                    parts.append({"inline_data": {"mime_type": mime, "data": clean_b64}})
                contents.append({"role": g_role, "parts": parts})

        gen_cfg: dict[str, Any] = {
            "temperature": req.temperature,
            "maxOutputTokens": req.max_tokens,
        }
        if req.max_reasoning_tokens is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": req.max_reasoning_tokens}
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        return payload

    async def count_input_tokens(self, req: GenerationRequest) -> TokenBoundResult | None:
        """Query Gemini :countTokens endpoint for an exact preflight input token count."""
        if not self.is_configured or not req.model_id.strip():
            return None
        try:
            full_payload = self._build_payload(req)
        except Exception:
            return None
        count_payload: dict[str, Any] = {"contents": full_payload["contents"]}
        if "systemInstruction" in full_payload:
            count_payload["systemInstruction"] = full_payload["systemInstruction"]
        url = f"{self.base_url}/models/{req.model_id}:countTokens"
        try:
            async with self._client() as client:
                resp = await client.post(
                    url, headers=self._headers(json_body=True), json=count_payload
                )
            self._raise_for_status(resp)
            data = resp.json()
            total_tokens = int(data["totalTokens"])
        except Exception:
            return None
        if total_tokens <= 0:
            return None
        img_cnt = 1 if req.image_b64 is not None else 0
        return TokenBoundResult(
            tokens=total_tokens,
            bound_kind="exact_provider_count",
            provider="gemini",
            model_id=req.model_id,
            request_digest_sha256=compute_request_digest(
                "gemini",
                req.model_id,
                req.messages,
                tools=req.tools,
                tool_choice=req.tool_choice,
                image_b64=req.image_b64,
            ),
            image_count=img_cnt,
            image_tokens_bounded=True,
            estimation_mode="gemini_count_tokens_api",
            reason="authoritative Gemini :countTokens endpoint",
        )

    def _parse_response(
        self, req: GenerationRequest, data: dict[str, Any], elapsed_ms: float
    ) -> GenerationResult:
        candidates = data.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))

        usage = data.get("usageMetadata", {})
        tokens_in = int(usage.get("promptTokenCount", 0) or 0)
        tokens_out = int(usage.get("candidatesTokenCount", 0) or 0)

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

    async def generate_once(self, req: GenerationRequest) -> GenerationResult:
        """Execute one generation attempt (raises ProviderTransientError on 429/5xx)."""
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GEMINI_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req)
        t0 = time.perf_counter()
        data = await self._post_generate_once(req.model_id, payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        if not self.is_configured:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                "GEMINI_API_KEY is not configured.",
                status_code=503,
            )
        payload = self._build_payload(req)
        t0 = time.perf_counter()
        try:
            data = await self._post_generate(req.model_id, payload)
        except ProviderTransientError as exc:
            raise NeuroRouteError(
                ErrorCode.RATE_LIMITED,
                f"Gemini transient failure after retries: {exc}",
                status_code=503,
            ) from exc
        except asyncio.CancelledError:
            raise
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._parse_response(req, data, elapsed_ms)

"""Provider interfaces, atomic call ledger (12AL), and paid-spend guard (12AI, AZ, F4)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import re
import socket
import sqlite3
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from neuroroute.core.schemas import (
    ActualProviderCost,
    BillingStatus,
    ErrorCode,
    ExecutionTopology,
    MockScenarioContext,
    NeuroRouteError,
    ProviderUsage,
)

if TYPE_CHECKING:
    from neuroroute.core.config import AppConfig, ModelTierConfig

SUPPORTED_UPPER_BOUND_PROVIDERS = frozenset({"openrouter", "groq", "gemini"})
SUPPORTED_OPERATOR_TIERS = frozenset({"S", "M", "L", "V", "VIS"})
LOCAL_OPERATOR_KEY_ID = "local-operator-v1"
LOCAL_OPERATOR_ATTEST_ENV = "NEUROROUTE_ATTEST_KEY"
MIN_OPERATOR_ATTEST_KEY_BYTES = 32
MAX_OPERATOR_BILLING_AGE_S = 86400
MAX_OPERATOR_BILLING_EXPIRY_HORIZON_S = 86400
DEFAULT_OPERATOR_BILLING_TTL_S = 3600
TRUSTED_BILLING_SOURCES = frozenset(
    {
        "openrouter_models_api",
        "groq_account_probe",
        "gemini_billing_audit",
        "provider_billing_api",
        "provider_account_probe",
    }
)
TRUSTED_PRICING_SOURCES = frozenset(
    {
        "openrouter_models_api",
        "openrouter_pricing_api",
        "groq_pricing_api",
        "groq_account_probe",
        "gemini_pricing_api",
        "gemini_billing_audit",
        "provider_pricing_api",
        "signed_pricing_attestation",
    }
)
TRUSTED_CAPABILITY_SOURCES = frozenset(
    {
        "safe_generation_probe",
        "bounded_generation_check",
        "provider_generation_probe",
        "provider_invoke_receipt",
    }
)
KNOWN_PAID_MODEL_IDS = frozenset(
    {
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "openai/gpt-4-turbo",
        "openai/gpt-4",
        "openai/gpt-oss-120b",
        "anthropic/claude-3.5-sonnet",
        "anthropic/claude-3.7-sonnet",
        "anthropic/claude-3-opus",
        "google/gemini-pro-1.5",
    }
)
MAX_PRICING_AGE_S = 86400
MAX_PRICING_EXPIRY_HORIZON_S = 86400
MAX_CAPABILITY_AGE_S = 3600
MAX_CAPABILITY_EXPIRY_HORIZON_S = 3600
_PRICING_SIGN_DOMAIN = "neuroroute:pricing:v1:"
_CAPABILITY_SIGN_DOMAIN = "neuroroute:capability:v1:"
_BILLING_SIGN_DOMAIN = "neuroroute:billing:v1:"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_B64_PADDED_RE = re.compile(r"^[A-Za-z0-9+/=_-]+={1,2}$")
_OPENAI_ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool", "developer"})
_OPENAI_ALLOWED_MSG_KEYS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls"})
_GEMINI_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
_GEMINI_ALLOWED_MSG_KEYS = frozenset({"role", "content"})
TokenBoundKind = Literal["exact_provider_count", "proven_upper_bound", "conservative_estimate"]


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
    max_reasoning_tokens: int | None = None
    image_b64: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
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


class BillingVerificationEvidence(BaseModel):
    """Independently sourced billing eligibility evidence with explicit freshness/expiry."""

    provider: str
    model_id: str
    verified_billing: BillingStatus
    source: str
    verified_at: datetime
    expires_at: datetime
    free_rpm_limit: int | None = None
    free_rpd_limit: int | None = None
    free_tpm_limit: int | None = None


class SignedBillingAttestation(BaseModel):
    """Cryptographically signed local operator FREE billing attestation (non-paid only)."""

    schema_version: Literal["1.0"] = "1.0"
    attestation_id: str
    key_id: str
    tier: str
    provider: str
    model_id: str
    billing_classification: Literal["operator_attested_free"] = "operator_attested_free"
    verified_billing: Literal["free"] = "free"
    origin: str = "local_operator_attestation"
    source_note: str
    free_rpm_limit: int
    free_rpd_limit: int
    free_tpm_limit: int
    verified_at: datetime
    expires_at: datetime
    signature_alg: Literal["hmac-sha256"] = "hmac-sha256"
    signature_hex: str


class GenerationCapabilityEvidence(BaseModel):
    """Legacy unsigned capability model (rejected by Round 4 verifier)."""

    provider: str
    model_id: str
    capable: bool
    status: Literal["verified", "denied_or_unsupported"] = "verified"
    source: str
    verified_at: datetime
    expires_at: datetime
    reason: str = "ok"


class PricingVerificationEvidence(BaseModel):
    """Legacy unsigned pricing model (rejected by Round 4 verifier)."""

    provider: str
    model_id: str
    usd_per_1k_in: float
    usd_per_1k_out: float
    usd_per_1k_reasoning: float | None = None
    usd_per_image: float | None = None
    currency: str = "USD"
    pricing_units: str = "per_1k_tokens"
    max_input_tokens: int
    max_output_tokens: int | None = None
    source: str
    verified_at: datetime
    effective_date: datetime
    expires_at: datetime


class SignedPricingAttestation(BaseModel):
    """Cryptographically signed pricing attestation bound to provider, model, and artifacts."""

    schema_version: Literal["1.0"] = "1.0"
    attestation_id: str
    key_id: str
    provider: str
    model_id: str
    usd_per_1k_in: float
    usd_per_1k_out: float
    usd_per_1k_reasoning: float | None = None
    usd_per_image: float | None = None
    currency: str = "USD"
    pricing_units: str = "per_1k_tokens"
    max_input_tokens: int
    max_output_tokens: int | None = None
    source_artifact_id: str
    source_digest_sha256: str
    origin: str
    verified_at: datetime
    effective_date: datetime
    expires_at: datetime
    signature_alg: Literal["hmac-sha256"] = "hmac-sha256"
    signature_hex: str


class SignedCapabilityAttestation(BaseModel):
    """Cryptographically signed generation-capability attestation bound to a probe execution."""

    schema_version: Literal["1.0"] = "1.0"
    attestation_id: str
    key_id: str
    provider: str
    model_id: str
    capable: bool
    status: Literal["verified", "denied_or_unsupported"] = "verified"
    probe_mode: Literal["bounded_generation_probe", "invoke_receipt"]
    probe_request_digest_sha256: str
    probe_response_digest_sha256: str
    origin: str
    verified_at: datetime
    expires_at: datetime
    reason: str = "ok"
    signature_alg: Literal["hmac-sha256"] = "hmac-sha256"
    signature_hex: str


class TokenBoundResult(BaseModel):
    """Input token bound distinguishing estimates from proven/provider-exact counts."""

    tokens: int
    bound_kind: TokenBoundKind
    provider: str
    model_id: str = ""
    request_digest_sha256: str = ""
    image_count: int = 0
    image_tokens_bounded: bool = False
    tool_schema_tokens: int = 0
    estimation_mode: str = "conservative_estimate"
    reason: str = ""


InputTokenEstimate = TokenBoundResult


class SpendReservation(BaseModel):
    """Exact pre-dispatch reservation identity tracked across dispatch and reconciliation."""

    reservation_id: str
    provider: str
    model_id: str
    billing: BillingStatus
    reserved_usd: float
    dispatched: bool = False
    status: str = "reserved"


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

    async def count_input_tokens(self, req: GenerationRequest) -> TokenBoundResult | None:
        """Return exact preflight input token count when authoritatively supported, else None."""
        _ = req
        return None


def _block_unbounded(msg: str) -> NeuroRouteError:
    return NeuroRouteError(ErrorCode.PAID_PROVIDER_BLOCKED, msg, status_code=403)


def _normalize_dt(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sign_payload(domain: str, payload: dict[str, Any], secret: bytes) -> str:
    msg = (domain + _canonical_json(payload)).encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def _verify_signature(
    domain: str,
    payload: dict[str, Any],
    signature_hex: str,
    key_id: str,
    trust_roots: dict[str, bytes],
) -> None:
    if not trust_roots:
        raise ValueError("No attestation trust roots configured; cannot authenticate evidence.")
    if not key_id or key_id not in trust_roots:
        raise ValueError(f"Untrusted attestation key_id: {key_id!r}.")
    secret = trust_roots[key_id]
    if not isinstance(secret, bytes) or not secret:
        raise ValueError(f"Invalid trust-root secret for key_id={key_id!r}.")
    sig_norm = signature_hex.strip().lower()
    if not _HEX64_RE.match(sig_norm):
        raise ValueError("Attestation signature_hex must be 64-char hex HMAC-SHA256.")
    expected = _sign_payload(domain, payload, secret)
    if not hmac.compare_digest(expected, sig_norm):
        raise ValueError("Attestation signature verification failed (invalid or tampered).")


def load_local_operator_key(*, required: bool = False) -> tuple[bytes | None, str | None]:
    """Load and validate NEUROROUTE_ATTEST_KEY (>= 32 bytes random key material).

    Never includes the secret value in returned diagnostics or raised exceptions.
    """
    raw = os.getenv(LOCAL_OPERATOR_ATTEST_ENV)
    if raw is None or not raw.strip():
        msg = (
            f"{LOCAL_OPERATOR_ATTEST_ENV} is not set in the process environment; "
            "local operator attestations remain unverified."
        )
        if required:
            raise ValueError(msg)
        return None, msg

    if raw != raw.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        msg = (
            f"{LOCAL_OPERATOR_ATTEST_ENV} is malformed (contains leading/trailing whitespace "
            "or control characters)."
        )
        if required:
            raise ValueError(msg)
        return None, msg

    key_bytes: bytes
    if _HEX_RE.match(raw):
        if len(raw) % 2 != 0:
            msg = f"{LOCAL_OPERATOR_ATTEST_ENV} hex value must have an even number of hex digits."
            if required:
                raise ValueError(msg)
            return None, msg
        key_bytes = bytes.fromhex(raw)
    elif _B64_PADDED_RE.match(raw):
        try:
            padded = raw + ("=" * ((-len(raw)) % 4))
            decoder = base64.urlsafe_b64decode if ("-" in raw or "_" in raw) else base64.b64decode
            key_bytes = decoder(padded.encode("ascii"))
        except Exception:
            key_bytes = raw.encode("utf-8")
    else:
        key_bytes = raw.encode("utf-8")

    if len(key_bytes) < MIN_OPERATOR_ATTEST_KEY_BYTES:
        msg = (
            f"{LOCAL_OPERATOR_ATTEST_ENV} is invalid: requires at least "
            f"{MIN_OPERATOR_ATTEST_KEY_BYTES} bytes of key material."
        )
        if required:
            raise ValueError(msg)
        return None, msg

    if len(set(key_bytes)) < 4:
        msg = (
            f"{LOCAL_OPERATOR_ATTEST_ENV} is invalid: key material lacks randomness "
            "(trivial repeated byte pattern)."
        )
        if required:
            raise ValueError(msg)
        return None, msg

    return key_bytes, None


def normalize_trust_roots(
    trust_roots: dict[str, bytes | str] | None = None,
    *,
    env_var: str = "",
) -> dict[str, bytes]:
    """Build normalized {key_id: bytes} keyring from explicit mapping or env path."""
    out: dict[str, bytes] = {}
    if env_var:
        raw_path = os.getenv(env_var, "").strip()
        if raw_path:
            p = Path(raw_path)
            if p.is_file():
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(k, str) and isinstance(v, str) and k.strip() and v:
                            out[k.strip()] = v.encode("utf-8")
    if trust_roots:
        for k, v in trust_roots.items():
            if isinstance(k, str) and k.strip():
                b = v if isinstance(v, bytes) else str(v).encode("utf-8")
                if b:
                    out[k.strip()] = b
    return out


def compute_request_digest(
    provider: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    image_b64: str | None = None,
) -> str:
    """Compute canonical SHA-256 digest binding a token bound to the exact request."""
    img_digest = (
        hashlib.sha256(image_b64.encode("utf-8")).hexdigest() if image_b64 is not None else None
    )
    payload = {
        "provider": provider.strip().lower(),
        "model_id": model_id,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "image_sha256": img_digest,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def estimate_conservative_input_tokens(
    messages: list[dict[str, Any]],
    model_id: str = "",
    *,
    provider: str = "openrouter",
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    image_b64: str | None = None,
) -> TokenBoundResult:
    """Validate provider request shape and compute a conservative estimate (NOT a universal proof).

    Returns `bound_kind='conservative_estimate'`. Paid dispatch rejects conservative estimates
    unless an exact provider token count (`exact_provider_count`) or proven bound is verified.
    Multimodal images are NEVER claimed to be bounded by an arbitrary constant allowance.
    """
    prov = provider.strip().lower()
    if prov not in SUPPORTED_UPPER_BOUND_PROVIDERS:
        raise _block_unbounded(
            f"Unsupported provider '{provider}' for request validation and token bounding."
        )
    if not isinstance(messages, list) or not messages:
        raise _block_unbounded("Request messages must be a non-empty list.")

    req_digest = compute_request_digest(
        prov, model_id, messages, tools=tools, tool_choice=tool_choice, image_b64=image_b64
    )
    total = 32
    image_count = 1 if image_b64 is not None else 0
    tool_tokens = 0

    if prov == "gemini":
        if tools is not None or tool_choice is not None:
            raise _block_unbounded(
                "Gemini payload builder does not support 'tools'/'tool_choice' cost bounding."
            )
        has_system = False
        for msg in messages:
            if not isinstance(msg, dict):
                raise _block_unbounded("Gemini message entry must be a dict.")
            extra_keys = set(msg.keys()) - _GEMINI_ALLOWED_MSG_KEYS
            if extra_keys:
                raise _block_unbounded(
                    f"Unsupported Gemini message fields: {sorted(extra_keys)}."
                )
            role = msg.get("role")
            if not isinstance(role, str) or role not in _GEMINI_ALLOWED_ROLES:
                raise _block_unbounded(f"Unsupported Gemini message role: {role!r}.")
            content = msg.get("content")
            if not isinstance(content, str):
                raise _block_unbounded(
                    "Gemini request content must be a string; structured parts unsupported."
                )
            if role == "system":
                has_system = True
            total += len(role.encode("utf-8")) + len(content.encode("utf-8")) + 24
        if has_system:
            total += 16
        reason = (
            "unbounded multimodal image tokens (no fixed constant allowance)"
            if image_count > 0
            else "utf8 byte framing estimate (not a proven universal tokenizer upper bound)"
        )
        return TokenBoundResult(
            tokens=total,
            bound_kind="conservative_estimate",
            provider=prov,
            model_id=model_id,
            request_digest_sha256=req_digest,
            image_count=image_count,
            image_tokens_bounded=False,
            tool_schema_tokens=0,
            estimation_mode="conservative_estimate",
            reason=reason,
        )

    # OpenAI-compatible chat schema (openrouter / groq)
    for msg in messages:
        if not isinstance(msg, dict):
            raise _block_unbounded("Chat message entry must be a dict.")
        extra_keys = set(msg.keys()) - _OPENAI_ALLOWED_MSG_KEYS
        if extra_keys:
            raise _block_unbounded(
                f"Unsupported chat message fields for '{prov}': {sorted(extra_keys)}."
            )
        role = msg.get("role")
        if not isinstance(role, str) or role not in _OPENAI_ALLOWED_ROLES:
            raise _block_unbounded(f"Unsupported chat role for '{prov}': {role!r}.")
        total += len(role.encode("utf-8")) + 24

        name = msg.get("name")
        if name is not None:
            if not isinstance(name, str):
                raise _block_unbounded("Message 'name' must be a string.")
            total += len(name.encode("utf-8")) + 8

        tc_id = msg.get("tool_call_id")
        if tc_id is not None:
            if not isinstance(tc_id, str):
                raise _block_unbounded("Message 'tool_call_id' must be a string.")
            total += len(tc_id.encode("utf-8")) + 8

        tool_calls = msg.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise _block_unbounded("Message 'tool_calls' must be a list.")
            total += len(json.dumps(tool_calls, ensure_ascii=False).encode("utf-8")) + (
                16 * len(tool_calls)
            )

        content = msg.get("content")
        if content is None:
            if tool_calls is None:
                raise _block_unbounded("Message 'content' cannot be None without 'tool_calls'.")
        elif isinstance(content, str):
            total += len(content.encode("utf-8"))
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise _block_unbounded("Structured message content parts must be dicts.")
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    ptxt = part.get("text")
                    if not isinstance(ptxt, str):
                        raise _block_unbounded("Text content part missing string 'text'.")
                    total += len(ptxt.encode("utf-8")) + 8
                elif ptype == "image_url":
                    img_val = part.get("image_url")
                    url_str = img_val.get("url") if isinstance(img_val, dict) else img_val
                    if not isinstance(url_str, str) or not url_str.strip():
                        raise _block_unbounded("Invalid 'image_url' content part.")
                    if not url_str.strip().lower().startswith("data:"):
                        raise _block_unbounded(
                            "External non-data image_url inputs cannot be bounded safely."
                        )
                    image_count += 1
                else:
                    raise _block_unbounded(
                        f"Unsupported structured content part type {ptype!r} for '{prov}'."
                    )
        else:
            raise _block_unbounded(
                f"Unsupported message content type '{type(content).__name__}' for '{prov}'."
            )

    if tools is not None:
        if not isinstance(tools, list):
            raise _block_unbounded("Request 'tools' must be a list of function schemas.")
        for tool in tools:
            if (
                not isinstance(tool, dict)
                or tool.get("type") != "function"
                or not isinstance(tool.get("function"), dict)
            ):
                raise _block_unbounded("Unsupported tool definition in 'tools'.")
        tool_bytes = len(json.dumps(tools, ensure_ascii=False).encode("utf-8"))
        tool_tokens += tool_bytes + 64 + (16 * len(tools))
        total += tool_tokens

    if tool_choice is not None:
        if not isinstance(tool_choice, str | dict):
            raise _block_unbounded("Unsupported 'tool_choice' structure.")
        tc_bytes = (
            len(tool_choice.encode("utf-8"))
            if isinstance(tool_choice, str)
            else len(json.dumps(tool_choice, ensure_ascii=False).encode("utf-8"))
        )
        tc_tokens = tc_bytes + 16
        tool_tokens += tc_tokens
        total += tc_tokens

    reason = (
        "unbounded multimodal image tokens (no fixed constant allowance)"
        if image_count > 0
        else "utf8 byte framing estimate (not a proven universal tokenizer upper bound)"
    )
    return TokenBoundResult(
        tokens=total,
        bound_kind="conservative_estimate",
        provider=prov,
        model_id=model_id,
        request_digest_sha256=req_digest,
        image_count=image_count,
        image_tokens_bounded=False,
        tool_schema_tokens=tool_tokens,
        estimation_mode="conservative_estimate",
        reason=reason,
    )


def compute_upper_bound_input_tokens(
    messages: list[dict[str, Any]],
    model_id: str = "",
    *,
    provider: str = "openrouter",
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    image_b64: str | None = None,
) -> int:
    """Return conservative byte-framing input token estimate (NOT a proven universal bound)."""
    return estimate_conservative_input_tokens(
        messages,
        model_id=model_id,
        provider=provider,
        tools=tools,
        tool_choice=tool_choice,
        image_b64=image_b64,
    ).tokens


def _pricing_signing_payload(att_dict: dict[str, Any]) -> dict[str, Any]:
    fields = {k: v for k, v in att_dict.items() if k != "signature_hex"}
    return fields


def issue_signed_pricing_attestation(
    *,
    attestation_id: str,
    key_id: str,
    secret_key: bytes | str,
    provider: str,
    model_id: str,
    usd_per_1k_in: float,
    usd_per_1k_out: float,
    usd_per_1k_reasoning: float | None = None,
    usd_per_image: float | None = None,
    max_input_tokens: int,
    max_output_tokens: int | None = None,
    source_artifact_id: str,
    source_digest_sha256: str,
    origin: str = "signed_pricing_pipeline",
    verified_at: datetime,
    effective_date: datetime,
    expires_at: datetime,
) -> SignedPricingAttestation:
    """Issue an HMAC-SHA256 signed pricing attestation (for trusted pipeline / test fixtures)."""
    v_at = _normalize_dt(verified_at)
    eff = _normalize_dt(effective_date)
    exp = _normalize_dt(expires_at)
    base_data: dict[str, Any] = {
        "schema_version": "1.0",
        "attestation_id": attestation_id,
        "key_id": key_id,
        "provider": provider,
        "model_id": model_id,
        "usd_per_1k_in": float(usd_per_1k_in),
        "usd_per_1k_out": float(usd_per_1k_out),
        "usd_per_1k_reasoning": (
            float(usd_per_1k_reasoning) if usd_per_1k_reasoning is not None else None
        ),
        "usd_per_image": float(usd_per_image) if usd_per_image is not None else None,
        "currency": "USD",
        "pricing_units": "per_1k_tokens",
        "max_input_tokens": int(max_input_tokens),
        "max_output_tokens": int(max_output_tokens) if max_output_tokens is not None else None,
        "source_artifact_id": source_artifact_id,
        "source_digest_sha256": source_digest_sha256.lower(),
        "origin": origin,
        "verified_at": v_at.isoformat(),
        "effective_date": eff.isoformat(),
        "expires_at": exp.isoformat(),
        "signature_alg": "hmac-sha256",
    }
    sec = secret_key if isinstance(secret_key, bytes) else secret_key.encode("utf-8")
    sig = _sign_payload(_PRICING_SIGN_DOMAIN, base_data, sec)
    return SignedPricingAttestation.model_validate({**base_data, "signature_hex": sig})


def verify_pricing_attestation(
    attestation: SignedPricingAttestation,
    *,
    trust_roots: dict[str, bytes],
    now: datetime | None = None,
    max_age_s: int = MAX_PRICING_AGE_S,
    max_expiry_horizon_s: int = MAX_PRICING_EXPIRY_HORIZON_S,
) -> None:
    """Verify pricing attestation signature, source binding, rates, limits, and temporal bounds."""
    if not isinstance(attestation, SignedPricingAttestation):
        raise ValueError("Pricing verification requires a SignedPricingAttestation.")
    if attestation.schema_version != "1.0":
        raise ValueError(f"Unsupported pricing schema_version: {attestation.schema_version!r}.")
    if attestation.signature_alg != "hmac-sha256":
        raise ValueError(f"Unsupported pricing signature_alg: {attestation.signature_alg!r}.")
    if not attestation.attestation_id.strip():
        raise ValueError("Pricing attestation_id must be non-empty.")
    if not attestation.provider.strip() or not attestation.model_id.strip():
        raise ValueError("Pricing verification requires non-empty provider and model_id.")
    if not attestation.source_artifact_id.strip():
        raise ValueError("Pricing source_artifact_id must be non-empty.")
    if not _HEX64_RE.match(attestation.source_digest_sha256.strip().lower()):
        raise ValueError("Pricing source_digest_sha256 must be a valid 64-char SHA-256 hex digest.")
    if not attestation.origin.strip():
        raise ValueError("Pricing origin must be non-empty.")
    if attestation.currency != "USD":
        raise ValueError(f"Pricing currency must be 'USD', got {attestation.currency!r}.")
    if attestation.pricing_units != "per_1k_tokens":
        raise ValueError(
            f"Pricing units must be 'per_1k_tokens', got {attestation.pricing_units!r}."
        )
    for fname, val in (
        ("usd_per_1k_in", attestation.usd_per_1k_in),
        ("usd_per_1k_out", attestation.usd_per_1k_out),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid {fname}={val!r}.")
    if attestation.usd_per_1k_reasoning is not None and (
        not math.isfinite(attestation.usd_per_1k_reasoning)
        or attestation.usd_per_1k_reasoning < 0.0
    ):
        raise ValueError(f"Invalid usd_per_1k_reasoning={attestation.usd_per_1k_reasoning!r}.")
    if attestation.usd_per_image is not None and (
        not math.isfinite(attestation.usd_per_image) or attestation.usd_per_image < 0.0
    ):
        raise ValueError(f"Invalid usd_per_image={attestation.usd_per_image!r}.")
    if attestation.max_input_tokens <= 0:
        raise ValueError("Pricing max_input_tokens must be > 0.")
    if attestation.max_output_tokens is not None and attestation.max_output_tokens <= 0:
        raise ValueError("Pricing max_output_tokens must be > 0 when provided.")

    v_at = _normalize_dt(attestation.verified_at)
    eff = _normalize_dt(attestation.effective_date)
    exp = _normalize_dt(attestation.expires_at)
    cur_now = _normalize_dt(now or datetime.now(UTC))

    # Reconstruct canonical signed representation (reject tampered timestamps/floats/fields)
    canonical_payload = _pricing_signing_payload(
        {
            "schema_version": attestation.schema_version,
            "attestation_id": attestation.attestation_id,
            "key_id": attestation.key_id,
            "provider": attestation.provider,
            "model_id": attestation.model_id,
            "usd_per_1k_in": float(attestation.usd_per_1k_in),
            "usd_per_1k_out": float(attestation.usd_per_1k_out),
            "usd_per_1k_reasoning": (
                float(attestation.usd_per_1k_reasoning)
                if attestation.usd_per_1k_reasoning is not None
                else None
            ),
            "usd_per_image": (
                float(attestation.usd_per_image)
                if attestation.usd_per_image is not None
                else None
            ),
            "currency": attestation.currency,
            "pricing_units": attestation.pricing_units,
            "max_input_tokens": int(attestation.max_input_tokens),
            "max_output_tokens": (
                int(attestation.max_output_tokens)
                if attestation.max_output_tokens is not None
                else None
            ),
            "source_artifact_id": attestation.source_artifact_id,
            "source_digest_sha256": attestation.source_digest_sha256.lower(),
            "origin": attestation.origin,
            "verified_at": v_at.isoformat(),
            "effective_date": eff.isoformat(),
            "expires_at": exp.isoformat(),
            "signature_alg": attestation.signature_alg,
        }
    )
    _verify_signature(
        _PRICING_SIGN_DOMAIN,
        canonical_payload,
        attestation.signature_hex,
        attestation.key_id,
        trust_roots,
    )

    if v_at > cur_now:
        raise ValueError("Pricing verified_at timestamp cannot be in the future.")
    if eff > cur_now:
        raise ValueError("Pricing effective_date cannot be in the future.")
    if exp <= v_at or exp <= eff:
        raise ValueError("Pricing expires_at must be after verified_at and effective_date.")
    if (cur_now - v_at) > timedelta(seconds=max(1, int(max_age_s))):
        raise ValueError("Pricing attestation exceeds maximum approved age.")
    if (exp - v_at) > timedelta(seconds=max(1, int(max_expiry_horizon_s))):
        raise ValueError("Pricing attestation expires_at exceeds maximum approved expiry horizon.")
    if exp <= cur_now:
        raise ValueError("Pricing attestation has expired.")


def issue_signed_capability_attestation(
    *,
    attestation_id: str,
    key_id: str,
    secret_key: bytes | str,
    provider: str,
    model_id: str,
    capable: bool,
    status: Literal["verified", "denied_or_unsupported"] = "verified",
    probe_mode: Literal["bounded_generation_probe", "invoke_receipt"] = "bounded_generation_probe",
    probe_request_digest_sha256: str,
    probe_response_digest_sha256: str,
    origin: str = "controlled_generation_probe_runner",
    verified_at: datetime,
    expires_at: datetime,
    reason: str = "ok",
) -> SignedCapabilityAttestation:
    """Issue an HMAC-SHA256 signed generation capability attestation."""
    v_at = _normalize_dt(verified_at)
    exp = _normalize_dt(expires_at)
    base_data: dict[str, Any] = {
        "schema_version": "1.0",
        "attestation_id": attestation_id,
        "key_id": key_id,
        "provider": provider,
        "model_id": model_id,
        "capable": bool(capable),
        "status": status,
        "probe_mode": probe_mode,
        "probe_request_digest_sha256": probe_request_digest_sha256.lower(),
        "probe_response_digest_sha256": probe_response_digest_sha256.lower(),
        "origin": origin,
        "verified_at": v_at.isoformat(),
        "expires_at": exp.isoformat(),
        "reason": reason,
        "signature_alg": "hmac-sha256",
    }
    sec = secret_key if isinstance(secret_key, bytes) else secret_key.encode("utf-8")
    sig = _sign_payload(_CAPABILITY_SIGN_DOMAIN, base_data, sec)
    return SignedCapabilityAttestation.model_validate({**base_data, "signature_hex": sig})


def verify_capability_attestation(
    attestation: SignedCapabilityAttestation,
    *,
    trust_roots: dict[str, bytes],
    now: datetime | None = None,
    max_age_s: int = MAX_CAPABILITY_AGE_S,
    max_expiry_horizon_s: int = MAX_CAPABILITY_EXPIRY_HORIZON_S,
) -> None:
    """Verify generation capability attestation signature, provenance, and freshness."""
    if not isinstance(attestation, SignedCapabilityAttestation):
        raise ValueError("Capability verification requires SignedCapabilityAttestation.")
    if attestation.schema_version != "1.0" or attestation.signature_alg != "hmac-sha256":
        raise ValueError("Unsupported capability attestation version or algorithm.")
    if not attestation.attestation_id.strip() or not attestation.origin.strip():
        raise ValueError("Capability attestation missing attestation_id or origin.")
    if not attestation.provider.strip() or not attestation.model_id.strip():
        raise ValueError("Capability attestation missing provider or model_id.")
    if not _HEX64_RE.match(attestation.probe_request_digest_sha256.strip().lower()):
        raise ValueError("Invalid probe_request_digest_sha256.")
    if not _HEX64_RE.match(attestation.probe_response_digest_sha256.strip().lower()):
        raise ValueError("Invalid probe_response_digest_sha256.")
    if not attestation.capable and attestation.status == "verified":
        raise ValueError("Cannot attest status='verified' when capable=False.")
    if attestation.capable and attestation.status == "denied_or_unsupported":
        raise ValueError("Cannot attest status='denied_or_unsupported' when capable=True.")

    v_at = _normalize_dt(attestation.verified_at)
    exp = _normalize_dt(attestation.expires_at)
    cur_now = _normalize_dt(now or datetime.now(UTC))

    canonical_payload = {
        "schema_version": attestation.schema_version,
        "attestation_id": attestation.attestation_id,
        "key_id": attestation.key_id,
        "provider": attestation.provider,
        "model_id": attestation.model_id,
        "capable": bool(attestation.capable),
        "status": attestation.status,
        "probe_mode": attestation.probe_mode,
        "probe_request_digest_sha256": attestation.probe_request_digest_sha256.lower(),
        "probe_response_digest_sha256": attestation.probe_response_digest_sha256.lower(),
        "origin": attestation.origin,
        "verified_at": v_at.isoformat(),
        "expires_at": exp.isoformat(),
        "reason": attestation.reason,
        "signature_alg": attestation.signature_alg,
    }
    _verify_signature(
        _CAPABILITY_SIGN_DOMAIN,
        canonical_payload,
        attestation.signature_hex,
        attestation.key_id,
        trust_roots,
    )

    if v_at > cur_now:
        raise ValueError("Capability verified_at timestamp cannot be in the future.")
    if exp <= v_at:
        raise ValueError("Capability expires_at must be after verified_at.")
    if (cur_now - v_at) > timedelta(seconds=max(1, int(max_age_s))):
        raise ValueError("Capability attestation exceeds maximum approved age.")
    if (exp - v_at) > timedelta(seconds=max(1, int(max_expiry_horizon_s))):
        raise ValueError("Capability attestation expires_at exceeds maximum approved horizon.")
    if exp <= cur_now:
        raise ValueError("Capability attestation has expired.")


def _billing_signing_payload(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": data["schema_version"],
        "attestation_id": data["attestation_id"],
        "key_id": data["key_id"],
        "tier": data["tier"],
        "provider": data["provider"],
        "model_id": data["model_id"],
        "billing_classification": data["billing_classification"],
        "verified_billing": data["verified_billing"],
        "origin": data["origin"],
        "source_note": data["source_note"],
        "free_rpm_limit": int(data["free_rpm_limit"]),
        "free_rpd_limit": int(data["free_rpd_limit"]),
        "free_tpm_limit": int(data["free_tpm_limit"]),
        "verified_at": data["verified_at"],
        "expires_at": data["expires_at"],
        "signature_alg": data["signature_alg"],
    }


def issue_signed_billing_attestation(
    *,
    attestation_id: str,
    key_id: str = LOCAL_OPERATOR_KEY_ID,
    secret_key: bytes | str,
    tier: str,
    provider: str,
    model_id: str,
    source_note: str,
    free_rpm_limit: int,
    free_rpd_limit: int,
    free_tpm_limit: int,
    verified_at: datetime,
    expires_at: datetime,
    origin: str = "local_operator_attestation",
) -> SignedBillingAttestation:
    """Issue a domain-separated HMAC-SHA256 operator_attested_free billing attestation."""
    tier_u = tier.strip().upper()
    if tier_u not in SUPPORTED_OPERATOR_TIERS:
        raise ValueError(
            f"Unsupported attestation tier {tier!r}; supported: {sorted(SUPPORTED_OPERATOR_TIERS)}."
        )
    if not provider.strip() or not model_id.strip():
        raise ValueError("Billing attestation requires non-empty provider and model_id.")
    if not source_note.strip():
        raise ValueError("Billing attestation requires a non-empty --source note.")
    if int(free_rpm_limit) <= 0 or int(free_rpd_limit) <= 0 or int(free_tpm_limit) <= 0:
        raise ValueError("Billing quotas (--rpm, --rpd, --tpm) must all be positive integers.")
    v_at = _normalize_dt(verified_at)
    exp = _normalize_dt(expires_at)
    base_data: dict[str, Any] = {
        "schema_version": "1.0",
        "attestation_id": attestation_id,
        "key_id": key_id,
        "tier": tier_u,
        "provider": provider.strip(),
        "model_id": model_id.strip(),
        "billing_classification": "operator_attested_free",
        "verified_billing": "free",
        "origin": origin,
        "source_note": source_note.strip(),
        "free_rpm_limit": int(free_rpm_limit),
        "free_rpd_limit": int(free_rpd_limit),
        "free_tpm_limit": int(free_tpm_limit),
        "verified_at": v_at.isoformat(),
        "expires_at": exp.isoformat(),
        "signature_alg": "hmac-sha256",
    }
    sec = secret_key if isinstance(secret_key, bytes) else secret_key.encode("utf-8")
    sig = _sign_payload(_BILLING_SIGN_DOMAIN, _billing_signing_payload(base_data), sec)
    return SignedBillingAttestation.model_validate({**base_data, "signature_hex": sig})


def verify_billing_attestation(
    attestation: SignedBillingAttestation,
    *,
    trust_roots: dict[str, bytes],
    expected_tier: str | None = None,
    now: datetime | None = None,
    max_age_s: int = MAX_OPERATOR_BILLING_AGE_S,
    max_expiry_horizon_s: int = MAX_OPERATOR_BILLING_EXPIRY_HORIZON_S,
) -> None:
    """Verify local operator FREE billing attestation signature, binding, and freshness."""
    if not isinstance(attestation, SignedBillingAttestation):
        raise ValueError("Operator billing verification requires SignedBillingAttestation.")
    if attestation.schema_version != "1.0" or attestation.signature_alg != "hmac-sha256":
        raise ValueError("Unsupported billing attestation version or algorithm.")
    if (
        attestation.billing_classification != "operator_attested_free"
        or attestation.verified_billing != "free"
    ):
        raise ValueError("Operator billing attestation only permits operator_attested_free.")
    if attestation.tier not in SUPPORTED_OPERATOR_TIERS:
        raise ValueError(f"Unsupported tier in billing attestation: {attestation.tier!r}.")
    if expected_tier is not None and attestation.tier != expected_tier.strip().upper():
        raise ValueError(
            f"Billing attestation tier mismatch: expected {expected_tier!r}, "
            f"got {attestation.tier!r}."
        )
    if not attestation.attestation_id.strip() or not attestation.origin.strip():
        raise ValueError("Billing attestation missing attestation_id or origin.")
    if not attestation.provider.strip() or not attestation.model_id.strip():
        raise ValueError("Billing attestation missing provider or model_id.")
    if not attestation.source_note.strip():
        raise ValueError("Billing attestation missing source_note.")
    if (
        int(attestation.free_rpm_limit) <= 0
        or int(attestation.free_rpd_limit) <= 0
        or int(attestation.free_tpm_limit) <= 0
    ):
        raise ValueError("Billing attestation quotas must all be positive integers.")

    v_at = _normalize_dt(attestation.verified_at)
    exp = _normalize_dt(attestation.expires_at)
    cur_now = _normalize_dt(now or datetime.now(UTC))

    canonical_payload = _billing_signing_payload(
        {
            "schema_version": attestation.schema_version,
            "attestation_id": attestation.attestation_id,
            "key_id": attestation.key_id,
            "tier": attestation.tier,
            "provider": attestation.provider,
            "model_id": attestation.model_id,
            "billing_classification": attestation.billing_classification,
            "verified_billing": attestation.verified_billing,
            "origin": attestation.origin,
            "source_note": attestation.source_note,
            "free_rpm_limit": int(attestation.free_rpm_limit),
            "free_rpd_limit": int(attestation.free_rpd_limit),
            "free_tpm_limit": int(attestation.free_tpm_limit),
            "verified_at": v_at.isoformat(),
            "expires_at": exp.isoformat(),
            "signature_alg": attestation.signature_alg,
        }
    )
    _verify_signature(
        _BILLING_SIGN_DOMAIN,
        canonical_payload,
        attestation.signature_hex,
        attestation.key_id,
        trust_roots,
    )

    if v_at > cur_now:
        raise ValueError("Billing attestation verified_at timestamp cannot be in the future.")
    if exp <= v_at:
        raise ValueError("Billing attestation expires_at must be after verified_at.")
    if (cur_now - v_at) > timedelta(seconds=max(1, int(max_age_s))):
        raise ValueError("Billing attestation exceeds maximum approved age.")
    if (exp - v_at) > timedelta(seconds=max(1, int(max_expiry_horizon_s))):
        raise ValueError("Billing attestation expires_at exceeds maximum approved horizon.")
    if exp <= cur_now:
        raise ValueError("Billing attestation has expired.")


def compute_max_request_cost_usd(
    tier_cfg: ModelTierConfig,
    req: GenerationRequest,
    *,
    pricing_evidence: SignedPricingAttestation | PricingVerificationEvidence | None = None,
    pricing_trust_roots: dict[str, bytes] | None = None,
    token_count_result: TokenBoundResult | None = None,
    now: datetime | None = None,
    max_age_s: int = MAX_PRICING_AGE_S,
    max_expiry_horizon_s: int = MAX_PRICING_EXPIRY_HORIZON_S,
) -> float:
    """Compute worst-case USD cost using authenticated pricing and a proven/exact token bound.

    Fail-closed on:
    - unknown billing
    - unsigned PricingVerificationEvidence or missing/invalid SignedPricingAttestation
    - untrusted/tampered/expired/future/old pricing attestations
    - missing exact/proven token bound (NEVER accepts unverified estimates for paid dispatch)
    - unbounded image requests (NEVER accepts fixed arbitrary image token constants)
    - missing explicit usd_per_1k_reasoning when reasoning tokens > 0
    - missing usd_per_image when request contains images
    """
    if tier_cfg.provider == "mock" or tier_cfg.billing == "free":
        return 0.0

    if tier_cfg.billing != "paid":
        raise _block_unbounded(
            f"Model '{tier_cfg.model_id}' on provider '{tier_cfg.provider}' has "
            f"billing='{tier_cfg.billing}' and cannot be price-bounded fail-safely."
        )

    if tier_cfg.provider not in SUPPORTED_UPPER_BOUND_PROVIDERS or not tier_cfg.model_id.strip():
        raise _block_unbounded(
            f"No verified cost estimator exists for provider "
            f"'{tier_cfg.provider}' / model '{tier_cfg.model_id}'."
        )

    if not isinstance(pricing_evidence, SignedPricingAttestation):
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' blocked: "
            "cryptographically signed SignedPricingAttestation is required."
        )

    if (
        pricing_evidence.provider != tier_cfg.provider
        or pricing_evidence.model_id != tier_cfg.model_id
    ):
        raise _block_unbounded(
            f"Pricing attestation target mismatch: expected "
            f"({tier_cfg.provider}, {tier_cfg.model_id}), got "
            f"({pricing_evidence.provider}, {pricing_evidence.model_id})."
        )

    try:
        verify_pricing_attestation(
            pricing_evidence,
            trust_roots=pricing_trust_roots or {},
            now=now,
            max_age_s=max_age_s,
            max_expiry_horizon_s=max_expiry_horizon_s,
        )
    except ValueError as exc:
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' has invalid/stale "
            f"pricing attestation: {exc}"
        ) from exc

    est = estimate_conservative_input_tokens(
        req.messages,
        model_id=tier_cfg.model_id,
        provider=tier_cfg.provider,
        tools=req.tools,
        tool_choice=req.tool_choice,
        image_b64=req.image_b64,
    )

    if (
        token_count_result is None
        or token_count_result.bound_kind not in ("exact_provider_count", "proven_upper_bound")
        or token_count_result.provider != tier_cfg.provider
        or token_count_result.model_id != tier_cfg.model_id
        or token_count_result.request_digest_sha256 != est.request_digest_sha256
        or token_count_result.tokens <= 0
    ):
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' blocked: "
            "an exact provider token count or proven upper bound matching the request is required "
            "(heuristic/conservative estimate is insufficient for paid financial guarantees)."
        )

    if est.image_count > 0 and (
        not token_count_result.image_tokens_bounded
        or token_count_result.bound_kind != "exact_provider_count"
    ):
        raise _block_unbounded(
            f"Paid image request on '{tier_cfg.model_id}' blocked: image tokens lack an "
            "authoritative provider token count."
        )

    usd_in = float(pricing_evidence.usd_per_1k_in)
    usd_out = float(pricing_evidence.usd_per_1k_out)

    eff_max_in = int(pricing_evidence.max_input_tokens)
    if tier_cfg.max_input_tokens is not None:
        if tier_cfg.max_input_tokens <= 0:
            raise _block_unbounded(
                f"Paid model '{tier_cfg.model_id}' has invalid tier max_input_tokens."
            )
        eff_max_in = min(eff_max_in, int(tier_cfg.max_input_tokens))

    if token_count_result.tokens > eff_max_in:
        raise _block_unbounded(
            f"Verified input token count ({token_count_result.tokens}) exceeds model "
            f"max_input_tokens ({eff_max_in})."
        )

    usd_img_total = 0.0
    if est.image_count > 0:
        raw_img_price = pricing_evidence.usd_per_image
        if raw_img_price is None or not math.isfinite(raw_img_price) or raw_img_price < 0.0:
            raise _block_unbounded(
                f"Paid image request on '{tier_cfg.model_id}' blocked: missing verified "
                "usd_per_image pricing."
            )
        usd_img_total = float(raw_img_price) * est.image_count

    max_out_tokens = int(req.max_tokens)
    if max_out_tokens <= 0:
        raise _block_unbounded(
            f"Paid request blocked: max_tokens must be positive, got {req.max_tokens}."
        )
    max_out_caps = [
        c
        for c in (tier_cfg.max_output_tokens, pricing_evidence.max_output_tokens)
        if c is not None
    ]
    if max_out_caps and max_out_tokens > min(int(c) for c in max_out_caps):
        raise _block_unbounded(
            f"Paid request max_tokens ({max_out_tokens}) exceeds allowed max_output_tokens."
        )

    eff_reasoning = (
        req.max_reasoning_tokens
        if req.max_reasoning_tokens is not None
        else tier_cfg.max_reasoning_tokens
    )
    if eff_reasoning is None or int(eff_reasoning) < 0:
        raise _block_unbounded(
            f"Paid request blocked: invalid reasoning token budget ({eff_reasoning})."
        )
    eff_reasoning_tokens = int(eff_reasoning)
    usd_reasoning = 0.0
    if eff_reasoning_tokens > 0:
        if (
            pricing_evidence.usd_per_1k_reasoning is None
            or not math.isfinite(pricing_evidence.usd_per_1k_reasoning)
            or pricing_evidence.usd_per_1k_reasoning < 0.0
        ):
            raise _block_unbounded(
                f"Paid reasoning request on '{tier_cfg.model_id}' blocked: explicit verified "
                "usd_per_1k_reasoning rate is required (never falls back to output pricing)."
            )
        usd_reasoning = float(pricing_evidence.usd_per_1k_reasoning)

    upper_cost = round(
        (token_count_result.tokens / 1000.0) * usd_in
        + (max_out_tokens / 1000.0) * usd_out
        + (eff_reasoning_tokens / 1000.0) * usd_reasoning
        + usd_img_total,
        8,
    )
    if not math.isfinite(upper_cost) or upper_cost <= 0.0:
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' produced non-positive upper-bound USD cost "
            f"({upper_cost}); blocking fail-closed."
        )
    return upper_cost


class PaidSpendGuard:
    """Transactional SQLite cross-process paid-spend, attestation, topology, and quota guard."""

    def __init__(
        self,
        allow_paid_providers: bool = False,
        max_actual_cost_usd: float = 0.0,
        *,
        spend_ledger_path: Path | None = None,
        authoritative_spend_ledger_path: Path | None = None,
        expected_ledger_id: str | None = None,
        execution_topology: ExecutionTopology = "single_process",
        host_id: str | None = None,
        shared_ledger_guaranteed: bool = True,
        pricing_trust_roots: dict[str, bytes | str] | None = None,
        capability_trust_roots: dict[str, bytes | str] | None = None,
        billing_trust_roots: dict[str, bytes | str] | None = None,
        pricing_max_age_s: int = MAX_PRICING_AGE_S,
        pricing_max_expiry_horizon_s: int = MAX_PRICING_EXPIRY_HORIZON_S,
        capability_max_age_s: int = MAX_CAPABILITY_AGE_S,
        capability_max_expiry_horizon_s: int = MAX_CAPABILITY_EXPIRY_HORIZON_S,
        billing_max_age_s: int = MAX_OPERATOR_BILLING_AGE_S,
        billing_max_expiry_horizon_s: int = MAX_OPERATOR_BILLING_EXPIRY_HORIZON_S,
        explicit_ledger_path: bool | None = None,
    ) -> None:
        self.allow_paid_providers = allow_paid_providers
        self.max_actual_cost_usd = max(0.0, float(max_actual_cost_usd))
        self.execution_topology: ExecutionTopology = execution_topology
        self.host_id = (
            host_id.strip()
            if host_id and host_id.strip()
            else (os.getenv("NEUROROUTE_HOST_ID", "").strip() or socket.gethostname())
        )
        env_exp_id = os.getenv("NEUROROUTE_EXPECTED_LEDGER_ID", "").strip()
        self.expected_ledger_id = (
            expected_ledger_id.strip()
            if expected_ledger_id and expected_ledger_id.strip()
            else (env_exp_id or None)
        )
        env_auth_path = os.getenv("NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER", "").strip()
        auth_raw = (
            str(authoritative_spend_ledger_path).strip()
            if authoritative_spend_ledger_path is not None
            else env_auth_path
        )
        self.authoritative_ledger_path = Path(auth_raw).resolve() if auth_raw else None

        raw_path = str(spend_ledger_path).strip() if spend_ledger_path is not None else ""
        has_path = bool(raw_path) and raw_path.lower() != ":memory:"
        self._explicit_ledger_path = (
            has_path if explicit_ledger_path is None else (bool(explicit_ledger_path) and has_path)
        )
        if not has_path:
            tmp_dir = Path(tempfile.mkdtemp(prefix="nr_spend_guard_"))
            self.ledger_path = tmp_dir / "spend_ledger.db"
        else:
            assert spend_ledger_path is not None
            self.ledger_path = Path(spend_ledger_path)
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.shared_ledger_guaranteed = shared_ledger_guaranteed
        # Security boundary: pricing trust roots remain separate from NEUROROUTE_ATTEST_KEY
        self._pricing_trust_roots = normalize_trust_roots(
            pricing_trust_roots, env_var="NEUROROUTE_PRICING_TRUST_ROOT_PATH"
        )
        self._capability_trust_roots = normalize_trust_roots(
            capability_trust_roots, env_var="NEUROROUTE_CAPABILITY_TRUST_ROOT_PATH"
        )
        self._billing_trust_roots = normalize_trust_roots(
            billing_trust_roots, env_var="NEUROROUTE_BILLING_TRUST_ROOT_PATH"
        )
        op_key, op_err = load_local_operator_key(required=False)
        self._local_operator_key_error = op_err
        if op_key is not None:
            self._local_operator_key_status = "configured"
            self._capability_trust_roots.setdefault(LOCAL_OPERATOR_KEY_ID, op_key)
            self._billing_trust_roots.setdefault(LOCAL_OPERATOR_KEY_ID, op_key)
        else:
            raw_env_key = os.getenv(LOCAL_OPERATOR_ATTEST_ENV)
            self._local_operator_key_status = (
                "invalid" if raw_env_key is not None and raw_env_key.strip() else "missing"
            )
        self.pricing_max_age_s = max(1, int(pricing_max_age_s))
        self.pricing_max_expiry_horizon_s = max(1, int(pricing_max_expiry_horizon_s))
        self.capability_max_age_s = max(1, int(capability_max_age_s))
        self.capability_max_expiry_horizon_s = max(1, int(capability_max_expiry_horizon_s))
        self.billing_max_age_s = max(1, int(billing_max_age_s))
        self.billing_max_expiry_horizon_s = max(1, int(billing_max_expiry_horizon_s))
        self._lock = asyncio.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.ledger_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        import time

        # Retry/serialize initial SQLite WAL + schema creation across simultaneous workers
        for attempt in range(20):
            try:
                with self._connect() as conn:
                    conn.execute("PRAGMA busy_timeout=30000")
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS ledger_state (
                            id INTEGER PRIMARY KEY CHECK (id = 1),
                            ledger_id TEXT,
                            host_id TEXT,
                            canonical_path TEXT,
                            topology TEXT,
                            spent_usd REAL NOT NULL,
                            reserved_usd REAL NOT NULL,
                            breached INTEGER NOT NULL,
                            breach_reason TEXT
                        )
                        """
                    )
                    ls_cols = {
                        r["name"]
                        for r in conn.execute("PRAGMA table_info(ledger_state)").fetchall()
                    }
                    for col_name in ("ledger_id", "host_id", "canonical_path", "topology"):
                        if col_name not in ls_cols:
                            conn.execute(f"ALTER TABLE ledger_state ADD COLUMN {col_name} TEXT")
                    resolved_canon = str(self.ledger_path.resolve())
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO ledger_state (
                            id, ledger_id, host_id, canonical_path, topology,
                            spent_usd, reserved_usd, breached, breach_reason
                        ) VALUES (1, ?, ?, ?, ?, 0.0, 0.0, 0, NULL)
                        """,
                        (
                            f"ldg_{uuid.uuid4().hex[:16]}",
                            self.host_id,
                            resolved_canon,
                            self.execution_topology,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE ledger_state
                        SET ledger_id = COALESCE(NULLIF(ledger_id, ''), ?),
                            host_id = COALESCE(NULLIF(host_id, ''), ?),
                            canonical_path = COALESCE(NULLIF(canonical_path, ''), ?),
                            topology = COALESCE(NULLIF(topology, ''), ?)
                        WHERE id = 1
                        """,
                        (
                            f"ldg_{uuid.uuid4().hex[:16]}",
                            self.host_id,
                            resolved_canon,
                            self.execution_topology,
                        ),
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS reservations (
                            reservation_id TEXT PRIMARY KEY,
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            billing TEXT NOT NULL,
                            reserved_usd REAL NOT NULL,
                            actual_usd REAL,
                            dispatched INTEGER NOT NULL DEFAULT 0,
                            status TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    res_cols = {
                        r["name"]
                        for r in conn.execute("PRAGMA table_info(reservations)").fetchall()
                    }
                    if "actual_usd" not in res_cols:
                        conn.execute("ALTER TABLE reservations ADD COLUMN actual_usd REAL")
                    if "dispatched" not in res_cols:
                        conn.execute(
                            "ALTER TABLE reservations ADD COLUMN dispatched "
                            "INTEGER NOT NULL DEFAULT 0"
                        )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS spend_audit_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            event TEXT NOT NULL,
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            detail_json TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS billing_verifications (
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            tier TEXT NOT NULL DEFAULT '',
                            verified_billing TEXT NOT NULL,
                            source TEXT NOT NULL,
                            verified_at TEXT NOT NULL,
                            expires_at TEXT NOT NULL,
                            free_rpm_limit INTEGER,
                            free_rpd_limit INTEGER,
                            free_tpm_limit INTEGER,
                            attestation_json TEXT NOT NULL DEFAULT '',
                            PRIMARY KEY (provider, model_id, tier)
                        )
                        """
                    )
                    bv_cols = {
                        r["name"]
                        for r in conn.execute("PRAGMA table_info(billing_verifications)").fetchall()
                    }
                    if "tier" not in bv_cols or "attestation_json" not in bv_cols:
                        conn.execute(
                            """
                            CREATE TABLE billing_verifications_v5 (
                                provider TEXT NOT NULL,
                                model_id TEXT NOT NULL,
                                tier TEXT NOT NULL DEFAULT '',
                                verified_billing TEXT NOT NULL,
                                source TEXT NOT NULL,
                                verified_at TEXT NOT NULL,
                                expires_at TEXT NOT NULL,
                                free_rpm_limit INTEGER,
                                free_rpd_limit INTEGER,
                                free_tpm_limit INTEGER,
                                attestation_json TEXT NOT NULL DEFAULT '',
                                PRIMARY KEY (provider, model_id, tier)
                            )
                            """
                        )
                        conn.execute(
                            """
                            INSERT INTO billing_verifications_v5 (
                                provider, model_id, tier, verified_billing, source,
                                verified_at, expires_at, free_rpm_limit,
                                free_rpd_limit, free_tpm_limit, attestation_json
                            )
                            SELECT provider, model_id, '', verified_billing, source,
                                   verified_at, expires_at, free_rpm_limit,
                                   free_rpd_limit, free_tpm_limit, ''
                            FROM billing_verifications
                            """
                        )
                        conn.execute("DROP TABLE billing_verifications")
                        conn.execute(
                            "ALTER TABLE billing_verifications_v5 RENAME TO billing_verifications"
                        )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS pricing_verifications (
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            usd_per_1k_in REAL NOT NULL,
                            usd_per_1k_out REAL NOT NULL,
                            usd_per_1k_reasoning REAL,
                            usd_per_image REAL,
                            currency TEXT NOT NULL,
                            pricing_units TEXT NOT NULL,
                            max_input_tokens INTEGER NOT NULL,
                            max_output_tokens INTEGER,
                            source TEXT NOT NULL,
                            verified_at TEXT NOT NULL,
                            effective_date TEXT NOT NULL,
                            expires_at TEXT NOT NULL,
                            attestation_json TEXT NOT NULL DEFAULT '',
                            PRIMARY KEY (provider, model_id)
                        )
                        """
                    )
                    pv_cols = {
                        r["name"]
                        for r in conn.execute("PRAGMA table_info(pricing_verifications)").fetchall()
                    }
                    if "attestation_json" not in pv_cols:
                        conn.execute(
                            "ALTER TABLE pricing_verifications ADD COLUMN "
                            "attestation_json TEXT NOT NULL DEFAULT ''"
                        )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS free_quota_counters (
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            window_key TEXT NOT NULL,
                            requests_used INTEGER NOT NULL,
                            tokens_used INTEGER NOT NULL DEFAULT 0,
                            PRIMARY KEY (provider, model_id, window_key)
                        )
                        """
                    )
                    fq_cols = {
                        r["name"]
                        for r in conn.execute(
                            "PRAGMA table_info(free_quota_counters)"
                        ).fetchall()
                    }
                    if "tokens_used" not in fq_cols:
                        conn.execute(
                            "ALTER TABLE free_quota_counters ADD COLUMN tokens_used "
                            "INTEGER NOT NULL DEFAULT 0"
                        )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS generation_capabilities (
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            capable INTEGER NOT NULL,
                            status TEXT NOT NULL,
                            source TEXT NOT NULL,
                            verified_at TEXT NOT NULL,
                            expires_at TEXT NOT NULL,
                            reason TEXT NOT NULL,
                            attestation_json TEXT NOT NULL DEFAULT '',
                            PRIMARY KEY (provider, model_id)
                        )
                        """
                    )
                    gc_cols = {
                        r["name"]
                        for r in conn.execute(
                            "PRAGMA table_info(generation_capabilities)"
                        ).fetchall()
                    }
                    if "attestation_json" not in gc_cols:
                        conn.execute(
                            "ALTER TABLE generation_capabilities ADD COLUMN "
                            "attestation_json TEXT NOT NULL DEFAULT ''"
                        )
                return
            except sqlite3.OperationalError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def _check_shared_ledger_guaranteed(self) -> None:
        if self.execution_topology == "multi_host":
            raise _block_unbounded(
                "Paid execution blocked: SQLite WAL cannot guarantee cross-host shared "
                "accounting in 'multi_host' topology (no centralized transactional ledger backend)."
            )
        unshared_env = os.getenv("NEUROROUTE_UNSHARED_WORKERS", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ) or os.getenv("NEUROROUTE_MULTI_HOST", "").strip().lower() in ("1", "true", "yes")
        if not self.shared_ledger_guaranteed or unshared_env:
            raise _block_unbounded(
                "Paid execution blocked: cross-process/multi-host shared spend ledger "
                "cannot be guaranteed in this configuration."
            )
        if not self._explicit_ledger_path:
            raise _block_unbounded(
                "Paid execution blocked: an explicit, persistent shared spend_ledger_path "
                "is required (no silent temp fallback)."
            )
        resolved_self = self.ledger_path.resolve()
        if (
            self.authoritative_ledger_path is not None
            and self.authoritative_ledger_path != resolved_self
        ):
            raise _block_unbounded(
                "Paid execution blocked: configured spend_ledger_path conflicts with "
                "authoritative deployment ledger path."
            )
        state = self._read_state()
        if self.expected_ledger_id is not None and state["ledger_id"] != self.expected_ledger_id:
            raise _block_unbounded(
                f"Paid execution blocked: conflicting ledger identity "
                f"(expected={self.expected_ledger_id!r}, actual={state['ledger_id']!r})."
            )
        if state["host_id"] and state["host_id"] != self.host_id:
            raise _block_unbounded(
                f"Paid execution blocked: SQLite ledger is bound to host {state['host_id']!r}, "
                f"refusing cross-host access from {self.host_id!r}."
            )

    def _read_state(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT ledger_id, host_id, canonical_path, topology, "
                "spent_usd, reserved_usd, breached, breach_reason "
                "FROM ledger_state WHERE id = 1"
            ).fetchone()
            assert row is not None
            return {
                "ledger_id": str(row["ledger_id"] or ""),
                "host_id": str(row["host_id"] or ""),
                "canonical_path": str(row["canonical_path"] or ""),
                "topology": str(row["topology"] or ""),
                "spent_usd": float(row["spent_usd"]),
                "reserved_usd": float(row["reserved_usd"]),
                "breached": bool(row["breached"]),
                "breach_reason": row["breach_reason"],
            }

    @property
    def ledger_id(self) -> str:
        return self._read_state()["ledger_id"]

    @property
    def spent_usd(self) -> float:
        return self._read_state()["spent_usd"]

    @property
    def reserved_usd(self) -> float:
        return self._read_state()["reserved_usd"]

    @property
    def is_breached(self) -> bool:
        return self._read_state()["breached"]

    @property
    def breach_reason(self) -> str | None:
        return self._read_state()["breach_reason"]

    @property
    def audit_events(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event, provider, model_id, detail_json, created_at "
                "FROM spend_audit_events ORDER BY id"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            detail = json.loads(r["detail_json"])
            out.append(
                {
                    "event": r["event"],
                    "provider": r["provider"],
                    "model_id": r["model_id"],
                    **detail,
                }
            )
        return out

    def record_billing_verification(self, evidence: BillingVerificationEvidence) -> None:
        """Persist independently sourced billing verification evidence into shared ledger."""
        src = evidence.source.strip().lower()
        if src.startswith("local_operator") or src.startswith("operator_"):
            raise ValueError(
                "Unsigned operator billing evidence is rejected; pass a cryptographically signed "
                "SignedBillingAttestation via record_billing_attestation()."
            )
        if src not in TRUSTED_BILLING_SOURCES:
            raise ValueError(f"Untrusted billing verification source: {evidence.source!r}.")
        if evidence.verified_billing not in ("free", "paid"):
            raise ValueError("Verified billing status must be 'free' or 'paid'.")
        if _normalize_dt(evidence.expires_at) <= _normalize_dt(evidence.verified_at):
            raise ValueError("Billing verification expires_at must be after verified_at.")

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO billing_verifications (
                        provider, model_id, tier, verified_billing, source,
                        verified_at, expires_at, free_rpm_limit,
                        free_rpd_limit, free_tpm_limit, attestation_json
                    ) VALUES (?, ?, '', ?, ?, ?, ?, ?, ?, ?, '')
                    """,
                    (
                        evidence.provider,
                        evidence.model_id,
                        evidence.verified_billing,
                        evidence.source,
                        _normalize_dt(evidence.verified_at).isoformat(),
                        _normalize_dt(evidence.expires_at).isoformat(),
                        evidence.free_rpm_limit,
                        evidence.free_rpd_limit,
                        evidence.free_tpm_limit,
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def record_billing_attestation(
        self,
        attestation: SignedBillingAttestation,
        *,
        expected_tier: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Verify and persist a local operator FREE billing attestation."""
        verify_billing_attestation(
            attestation,
            trust_roots=self._billing_trust_roots,
            expected_tier=expected_tier,
            now=now,
            max_age_s=self.billing_max_age_s,
            max_expiry_horizon_s=self.billing_max_expiry_horizon_s,
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO billing_verifications (
                        provider, model_id, tier, verified_billing, source,
                        verified_at, expires_at, free_rpm_limit,
                        free_rpd_limit, free_tpm_limit, attestation_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attestation.provider,
                        attestation.model_id,
                        attestation.tier,
                        attestation.verified_billing,
                        attestation.origin,
                        _normalize_dt(attestation.verified_at).isoformat(),
                        _normalize_dt(attestation.expires_at).isoformat(),
                        int(attestation.free_rpm_limit),
                        int(attestation.free_rpd_limit),
                        int(attestation.free_tpm_limit),
                        attestation.model_dump_json(),
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def get_billing_verification(
        self,
        provider: str,
        model_id: str,
        *,
        tier: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect and re-verify billing verification/attestation for a live model."""
        cur_now = _normalize_dt(now or datetime.now(UTC))
        tier_u = tier.strip().upper() if tier and tier.strip() else None
        with self._connect() as conn:
            if tier_u is not None:
                row = conn.execute(
                    """
                    SELECT provider, model_id, tier, verified_billing, source,
                           verified_at, expires_at, free_rpm_limit,
                           free_rpd_limit, free_tpm_limit, attestation_json
                    FROM billing_verifications
                    WHERE provider = ? AND model_id = ? AND tier = ?
                    """,
                    (provider, model_id, tier_u),
                ).fetchone()
                if row is None:
                    row = conn.execute(
                        """
                        SELECT provider, model_id, tier, verified_billing, source,
                               verified_at, expires_at, free_rpm_limit,
                               free_rpd_limit, free_tpm_limit, attestation_json
                        FROM billing_verifications
                        WHERE provider = ? AND model_id = ? AND tier = ''
                        """,
                        (provider, model_id),
                    ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT provider, model_id, tier, verified_billing, source,
                           verified_at, expires_at, free_rpm_limit,
                           free_rpd_limit, free_tpm_limit, attestation_json
                    FROM billing_verifications
                    WHERE provider = ? AND model_id = ?
                    ORDER BY CASE WHEN attestation_json != '' THEN 0 ELSE 1 END,
                             verified_at DESC
                    LIMIT 1
                    """,
                    (provider, model_id),
                ).fetchone()

        if row is None:
            return {
                "verified": False,
                "expired": False,
                "operator_attested_free": False,
                "operator_attestation_valid": False,
                "provider_billing_independently_verified": False,
                "billing_classification": "unverified",
                "reason": "no_verification_evidence",
            }

        raw_att = str(row["attestation_json"] or "").strip()
        src_str = str(row["source"] or "").strip().lower()
        is_operator_record = bool(raw_att) or src_str.startswith(
            ("local_operator", "operator_")
        )
        if is_operator_record:
            if not raw_att:
                return {
                    "verified": False,
                    "expired": False,
                    "operator_attested_free": False,
                    "operator_attestation_valid": False,
                    "provider_billing_independently_verified": False,
                    "billing_classification": "unverified",
                    "reason": "unsigned_operator_billing_rejected",
                }
            try:
                att = SignedBillingAttestation.model_validate_json(raw_att)
                if att.provider != provider or att.model_id != model_id:
                    raise ValueError("Billing attestation provider/model_id mismatch.")
                if str(row["tier"] or "") != att.tier:
                    raise ValueError("Billing attestation tier column mismatch.")
                if (
                    str(row["verified_billing"]) != att.verified_billing
                    or int(row["free_rpm_limit"] or 0) != int(att.free_rpm_limit)
                    or int(row["free_rpd_limit"] or 0) != int(att.free_rpd_limit)
                    or int(row["free_tpm_limit"] or 0) != int(att.free_tpm_limit)
                ):
                    raise ValueError("Billing attestation SQLite column integrity mismatch.")
                verify_billing_attestation(
                    att,
                    trust_roots=self._billing_trust_roots,
                    expected_tier=tier_u or att.tier,
                    now=cur_now,
                    max_age_s=self.billing_max_age_s,
                    max_expiry_horizon_s=self.billing_max_expiry_horizon_s,
                )
            except Exception as exc:
                reason_str = str(exc)
                expired_flag = "expired" in reason_str.lower()
                return {
                    "verified": False,
                    "expired": expired_flag,
                    "operator_attested_free": False,
                    "operator_attestation_valid": False,
                    "provider_billing_independently_verified": False,
                    "billing_classification": "expired" if expired_flag else "unverified",
                    "verified_at": row["verified_at"],
                    "expires_at": row["expires_at"],
                    "reason": reason_str,
                }
            return {
                "verified": True,
                "expired": False,
                "verified_billing": "free",
                "billing_classification": "operator_attested_free",
                "operator_attested_free": True,
                "operator_attestation_valid": True,
                "provider_billing_independently_verified": False,
                "key_id": att.key_id,
                "attestation_id": att.attestation_id,
                "tier": att.tier,
                "source": att.source_note,
                "origin": att.origin,
                "source_note": att.source_note,
                "verified_at": att.verified_at.isoformat(),
                "expires_at": att.expires_at.isoformat(),
                "free_rpm_limit": int(att.free_rpm_limit),
                "free_rpd_limit": int(att.free_rpd_limit),
                "free_tpm_limit": int(att.free_tpm_limit),
                "reason": "ok",
            }

        if src_str not in TRUSTED_BILLING_SOURCES:
            return {
                "verified": False,
                "expired": False,
                "operator_attested_free": False,
                "operator_attestation_valid": False,
                "provider_billing_independently_verified": False,
                "billing_classification": "unverified",
                "reason": "untrusted_source",
            }
        expires = _normalize_dt(datetime.fromisoformat(row["expires_at"]))
        if expires <= cur_now:
            return {
                "verified": False,
                "expired": True,
                "operator_attested_free": False,
                "operator_attestation_valid": False,
                "provider_billing_independently_verified": False,
                "billing_classification": "expired",
                "verified_billing": row["verified_billing"],
                "source": row["source"],
                "verified_at": row["verified_at"],
                "expires_at": row["expires_at"],
                "reason": "verification_expired",
            }
        return {
            "verified": True,
            "expired": False,
            "verified_billing": row["verified_billing"],
            "billing_classification": (
                "provider_verified_free"
                if row["verified_billing"] == "free"
                else "provider_verified_paid"
            ),
            "operator_attested_free": False,
            "operator_attestation_valid": False,
            "provider_billing_independently_verified": True,
            "source": row["source"],
            "verified_at": row["verified_at"],
            "expires_at": row["expires_at"],
            "free_rpm_limit": row["free_rpm_limit"],
            "free_rpd_limit": row["free_rpd_limit"],
            "free_tpm_limit": row["free_tpm_limit"],
            "reason": "ok",
        }

    def record_pricing_verification(self, evidence: PricingVerificationEvidence) -> None:
        """Reject unauthenticated PricingVerificationEvidence (signature is mandatory)."""
        _ = evidence
        raise ValueError(
            "Unsigned PricingVerificationEvidence is rejected; pass a cryptographically "
            "signed SignedPricingAttestation via record_pricing_attestation()."
        )

    def record_pricing_attestation(
        self,
        attestation: SignedPricingAttestation,
        *,
        now: datetime | None = None,
    ) -> None:
        """Verify and persist a signed pricing attestation into the shared ledger."""
        verify_pricing_attestation(
            attestation,
            trust_roots=self._pricing_trust_roots,
            now=now,
            max_age_s=self.pricing_max_age_s,
            max_expiry_horizon_s=self.pricing_max_expiry_horizon_s,
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO pricing_verifications (
                        provider, model_id, usd_per_1k_in, usd_per_1k_out,
                        usd_per_1k_reasoning, usd_per_image, currency, pricing_units,
                        max_input_tokens, max_output_tokens, source,
                        verified_at, effective_date, expires_at, attestation_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attestation.provider,
                        attestation.model_id,
                        float(attestation.usd_per_1k_in),
                        float(attestation.usd_per_1k_out),
                        (
                            float(attestation.usd_per_1k_reasoning)
                            if attestation.usd_per_1k_reasoning is not None
                            else None
                        ),
                        (
                            float(attestation.usd_per_image)
                            if attestation.usd_per_image is not None
                            else None
                        ),
                        attestation.currency,
                        attestation.pricing_units,
                        int(attestation.max_input_tokens),
                        (
                            int(attestation.max_output_tokens)
                            if attestation.max_output_tokens is not None
                            else None
                        ),
                        attestation.origin,
                        _normalize_dt(attestation.verified_at).isoformat(),
                        _normalize_dt(attestation.effective_date).isoformat(),
                        _normalize_dt(attestation.expires_at).isoformat(),
                        attestation.model_dump_json(),
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def get_pricing_evidence_model(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> SignedPricingAttestation | None:
        """Return and re-verify persisted SignedPricingAttestation for exact model, or None."""
        info = self.get_pricing_verification(provider, model_id, now=now)
        if not info.get("verified"):
            return None
        ev = info.get("evidence")
        return ev if isinstance(ev, SignedPricingAttestation) else None

    def get_pricing_verification(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect and re-verify cryptographic pricing attestation for a live paid model."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pricing_verifications WHERE provider = ? AND model_id = ?",
                (provider, model_id),
            ).fetchone()
        if row is None:
            return {"verified": False, "reason": "no_pricing_evidence"}
        raw_att = str(row["attestation_json"] or "").strip()
        if not raw_att:
            return {"verified": False, "reason": "missing_signed_pricing_attestation"}
        try:
            att = SignedPricingAttestation.model_validate_json(raw_att)
            if att.provider != provider or att.model_id != model_id:
                return {"verified": False, "reason": "pricing_attestation_target_mismatch"}
            verify_pricing_attestation(
                att,
                trust_roots=self._pricing_trust_roots,
                now=now,
                max_age_s=self.pricing_max_age_s,
                max_expiry_horizon_s=self.pricing_max_expiry_horizon_s,
            )
        except Exception as exc:
            return {"verified": False, "reason": str(exc), "source": row["source"]}
        return {
            "verified": True,
            "reason": "ok",
            "evidence": att,
            "source_artifact_id": att.source_artifact_id,
            "source_digest_sha256": att.source_digest_sha256,
        }

    def record_generation_capability(self, evidence: GenerationCapabilityEvidence) -> None:
        """Reject unauthenticated GenerationCapabilityEvidence (signed attestation required)."""
        _ = evidence
        raise ValueError(
            "Unsigned GenerationCapabilityEvidence is rejected; pass a cryptographically signed "
            "SignedCapabilityAttestation via record_generation_capability_attestation()."
        )

    def record_generation_capability_attestation(
        self,
        attestation: SignedCapabilityAttestation,
        *,
        now: datetime | None = None,
    ) -> None:
        """Verify and persist a signed generation capability attestation."""
        verify_capability_attestation(
            attestation,
            trust_roots=self._capability_trust_roots,
            now=now,
            max_age_s=self.capability_max_age_s,
            max_expiry_horizon_s=self.capability_max_expiry_horizon_s,
        )
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO generation_capabilities (
                        provider, model_id, capable, status, source,
                        verified_at, expires_at, reason, attestation_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attestation.provider,
                        attestation.model_id,
                        1 if attestation.capable else 0,
                        attestation.status,
                        attestation.origin,
                        _normalize_dt(attestation.verified_at).isoformat(),
                        _normalize_dt(attestation.expires_at).isoformat(),
                        attestation.reason,
                        attestation.model_dump_json(),
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def get_generation_capability(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect and re-verify cryptographic generation capability attestation."""
        if provider == "mock":
            return {
                "verified": True,
                "capable": True,
                "status": "verified",
                "expired": False,
                "source": "mock_local",
                "reason": "ok",
            }
        cur_now = _normalize_dt(now or datetime.now(UTC))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT provider, model_id, capable, status, source,
                       verified_at, expires_at, reason, attestation_json
                FROM generation_capabilities
                WHERE provider = ? AND model_id = ?
                """,
                (provider, model_id),
            ).fetchone()
        if row is None:
            return {
                "verified": False,
                "capable": False,
                "status": "unverified",
                "expired": False,
                "source": None,
                "reason": "no_generation_capability_evidence",
            }
        raw_att = str(row["attestation_json"] or "").strip()
        if not raw_att:
            return {
                "verified": False,
                "capable": False,
                "status": "unverified",
                "expired": False,
                "source": None,
                "reason": "unsigned_capability_record_rejected",
            }
        try:
            att = SignedCapabilityAttestation.model_validate_json(raw_att)
            if att.provider != provider or att.model_id != model_id:
                raise ValueError("Capability attestation target mismatch.")
            if bool(row["capable"]) != bool(att.capable) or str(row["status"]) != str(att.status):
                raise ValueError("Capability SQLite column integrity mismatch.")
            verify_capability_attestation(
                att,
                trust_roots=self._capability_trust_roots,
                now=cur_now,
                max_age_s=self.capability_max_age_s,
                max_expiry_horizon_s=self.capability_max_expiry_horizon_s,
            )
        except Exception as exc:
            reason_str = str(exc)
            expired_flag = "expired" in reason_str.lower()
            status_val = "expired" if expired_flag else "unverified"
            return {
                "verified": False,
                "capable": False,
                "status": status_val,
                "expired": expired_flag,
                "source": None,
                "verified_at": row["verified_at"],
                "expires_at": row["expires_at"],
                "reason": reason_str,
            }

        if not att.capable or att.status == "denied_or_unsupported":
            return {
                "verified": False,
                "capable": False,
                "status": "denied_or_unsupported",
                "expired": False,
                "source": att.origin,
                "attestation_id": att.attestation_id,
                "verified_at": att.verified_at.isoformat(),
                "expires_at": att.expires_at.isoformat(),
                "reason": att.reason or "denied_or_unsupported",
            }
        return {
            "verified": True,
            "capable": True,
            "status": "verified",
            "expired": False,
            "source": att.origin,
            "attestation_id": att.attestation_id,
            "probe_mode": att.probe_mode,
            "verified_at": att.verified_at.isoformat(),
            "expires_at": att.expires_at.isoformat(),
            "reason": att.reason or "ok",
        }

    def check_free_billing_eligible(
        self,
        provider: str,
        model_id: str,
        *,
        tier: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Verify live free-tier eligibility using signed operator or provider evidence."""
        if provider == "mock":
            return {"verified": True, "source": "mock_local"}
        info = self.get_billing_verification(provider, model_id, tier=tier, now=now)
        if not info.get("verified"):
            raise _block_unbounded(
                f"Model '{model_id}' on live provider '{provider}' has billing='free' "
                "in config without valid billing verification/attestation "
                f"({info.get('reason')})."
            )
        if info.get("verified_billing") != "free":
            raise _block_unbounded(
                f"Billing verification for '{provider}/{model_id}' reports "
                f"'{info.get('verified_billing')}', not 'free'."
            )
        return info

    def _has_paid_metadata_in_ledger(self, provider: str, model_id: str) -> str | None:
        with self._connect() as conn:
            p_row = conn.execute(
                "SELECT usd_per_1k_in, usd_per_1k_out, usd_per_1k_reasoning, usd_per_image "
                "FROM pricing_verifications WHERE provider = ? AND model_id = ?",
                (provider, model_id),
            ).fetchone()
            if p_row is not None:
                vals = [
                    p_row["usd_per_1k_in"],
                    p_row["usd_per_1k_out"],
                    p_row["usd_per_1k_reasoning"],
                    p_row["usd_per_image"],
                ]
                if any(v is not None and float(v) > 0.0 for v in vals):
                    return "existing pricing metadata in ledger identifies model as paid"
            b_row = conn.execute(
                "SELECT verified_billing FROM billing_verifications "
                "WHERE provider = ? AND model_id = ? AND verified_billing = 'paid' LIMIT 1",
                (provider, model_id),
            ).fetchone()
            if b_row is not None:
                return "existing billing record in ledger identifies model as paid"
        return None

    async def check_and_consume_free_quota(
        self,
        provider: str,
        model_id: str,
        *,
        rpm_limit: int | None = None,
        rpd_limit: int | None = None,
        tpm_limit: int | None = None,
        estimated_tokens: int | None = None,
        has_unbounded_images: bool = False,
        now: datetime | None = None,
    ) -> None:
        """Enforce free-tier RPM, RPD, and TPM quotas atomically across processes."""
        if provider == "mock":
            return
        if tpm_limit is not None:
            if has_unbounded_images:
                raise _block_unbounded(
                    f"Free-tier TPM quota check for '{provider}/{model_id}' blocked: "
                    "multimodal image token usage cannot be bounded."
                )
            if estimated_tokens is None or int(estimated_tokens) <= 0:
                raise _block_unbounded(
                    f"Free-tier TPM quota check for '{provider}/{model_id}' blocked: "
                    "token usage could not be bounded."
                )
        est_tok = max(0, int(estimated_tokens or 0))
        cur_now = _normalize_dt(now or datetime.now(UTC))
        min_key = f"rpm:{cur_now.strftime('%Y%m%d%H%M')}"
        day_key = f"rpd:{cur_now.strftime('%Y%m%d')}"
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if rpm_limit is not None or tpm_limit is not None:
                        r_row = conn.execute(
                            "SELECT requests_used, tokens_used FROM free_quota_counters "
                            "WHERE provider=? AND model_id=? AND window_key=?",
                            (provider, model_id, min_key),
                        ).fetchone()
                        used_min = int(r_row["requests_used"]) if r_row else 0
                        used_tok = int(r_row["tokens_used"]) if r_row else 0
                        if rpm_limit is not None and used_min >= rpm_limit:
                            raise NeuroRouteError(
                                ErrorCode.RATE_LIMITED,
                                (
                                    f"Free-tier RPM quota exceeded for "
                                    f"'{provider}/{model_id}' ({rpm_limit}/min)."
                                ),
                                status_code=429,
                            )
                        if tpm_limit is not None and (used_tok + est_tok) > tpm_limit:
                            raise NeuroRouteError(
                                ErrorCode.RATE_LIMITED,
                                (
                                    f"Free-tier TPM quota exceeded for "
                                    f"'{provider}/{model_id}' "
                                    f"({used_tok}+{est_tok}>{tpm_limit}/min)."
                                ),
                                status_code=429,
                            )
                    if rpd_limit is not None:
                        d_row = conn.execute(
                            "SELECT requests_used FROM free_quota_counters "
                            "WHERE provider=? AND model_id=? AND window_key=?",
                            (provider, model_id, day_key),
                        ).fetchone()
                        used_day = int(d_row["requests_used"]) if d_row else 0
                        if used_day >= rpd_limit:
                            raise NeuroRouteError(
                                ErrorCode.RATE_LIMITED,
                                (
                                    f"Free-tier daily RPD quota exceeded for "
                                    f"'{provider}/{model_id}' ({rpd_limit}/day)."
                                ),
                                status_code=429,
                            )
                    for wk in (min_key, day_key):
                        conn.execute(
                            """
                            INSERT INTO free_quota_counters (
                                provider, model_id, window_key, requests_used, tokens_used
                            )
                            VALUES (?, ?, ?, 1, ?)
                            ON CONFLICT(provider, model_id, window_key)
                            DO UPDATE SET
                                requests_used = requests_used + 1,
                                tokens_used = tokens_used + excluded.tokens_used
                            """,
                            (provider, model_id, wk, est_tok),
                        )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

    async def reconcile_free_actual_tokens(
        self,
        provider: str,
        model_id: str,
        *,
        reserved_tokens: int,
        actual_tokens: int,
        now: datetime | None = None,
    ) -> None:
        """Record any positive overage between actual provider tokens and reserved free TPM."""
        if provider == "mock":
            return
        overage = max(0, int(actual_tokens) - max(0, int(reserved_tokens)))
        if overage <= 0:
            return
        cur_now = _normalize_dt(now or datetime.now(UTC))
        min_key = f"rpm:{cur_now.strftime('%Y%m%d%H%M')}"
        day_key = f"rpd:{cur_now.strftime('%Y%m%d')}"
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for wk in (min_key, day_key):
                        conn.execute(
                            """
                            INSERT INTO free_quota_counters (
                                provider, model_id, window_key, requests_used, tokens_used
                            )
                            VALUES (?, ?, ?, 0, ?)
                            ON CONFLICT(provider, model_id, window_key)
                            DO UPDATE SET tokens_used = tokens_used + excluded.tokens_used
                            """,
                            (provider, model_id, wk, overage),
                        )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

    def _validate_paid_request(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None,
        *,
        tier: str | None = None,
        token_bound_kind: TokenBoundKind = "conservative_estimate",
        require_cost_estimate: bool = True,
        now: datetime | None = None,
    ) -> float:
        if provider == "mock":
            return 0.0

        if billing == "free":
            self.check_free_billing_eligible(provider, model_id, tier=tier, now=now)
            return 0.0

        if billing != "paid":
            raise _block_unbounded(
                f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                "and is blocked even when allow_paid_providers=true."
            )

        # Round 5: Paid dispatch is permanently disabled in this release regardless of
        # allow_paid_providers, pricing trust roots, pricing attestations, or token counters.
        raise _block_unbounded(
            f"paid_dispatch_not_supported: Paid dispatch for '{provider}/{model_id}' is "
            "permanently disabled in this release (operator free/mock tiers only)."
        )

    async def check_pre_count_policy(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        *,
        tier: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Verify paid policy, ledger topology, and signed pricing BEFORE calling countTokens."""
        self._validate_paid_request(
            provider,
            model_id,
            billing,
            estimated_cost_usd=None,
            tier=tier,
            token_bound_kind="exact_provider_count",
            require_cost_estimate=False,
            now=now,
        )

    async def check_policy(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None = None,
        *,
        tier: str | None = None,
        token_bound_kind: TokenBoundKind = "conservative_estimate",
        now: datetime | None = None,
    ) -> float:
        """Validate billing/pricing attestation, topology, bound kind, and headroom."""
        est = self._validate_paid_request(
            provider,
            model_id,
            billing,
            estimated_cost_usd,
            tier=tier,
            token_bound_kind=token_bound_kind,
            now=now,
        )
        if est == 0.0:
            return 0.0
        state = self._read_state()
        if state["breached"]:
            raise _block_unbounded(
                f"Paid spend cap previously breached ({state['breach_reason']})."
            )
        if state["spent_usd"] + state["reserved_usd"] + est > self.max_actual_cost_usd:
            raise _block_unbounded(
                f"Spend cap exceeded: max_actual_cost_usd={self.max_actual_cost_usd}, "
                f"spent={state['spent_usd']:.6f}, reserved={state['reserved_usd']:.6f}"
            )
        return est

    async def check_and_reserve(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None = None,
        *,
        tier: str | None = None,
        token_bound_kind: TokenBoundKind = "conservative_estimate",
        now: datetime | None = None,
    ) -> SpendReservation:
        """Atomically verify eligibility and reserve worst-case USD with unique reservation_id."""
        est = self._validate_paid_request(
            provider,
            model_id,
            billing,
            estimated_cost_usd,
            tier=tier,
            token_bound_kind=token_bound_kind,
            now=now,
        )
        if est == 0.0:
            return SpendReservation(
                reservation_id=f"free_{uuid.uuid4().hex[:12]}",
                provider=provider,
                model_id=model_id,
                billing=billing,
                reserved_usd=0.0,
                dispatched=False,
                status="free",
            )

        ts = datetime.now(UTC).isoformat()
        res_id = f"res_{uuid.uuid4().hex}"
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT spent_usd, reserved_usd, breached, breach_reason "
                        "FROM ledger_state WHERE id = 1"
                    ).fetchone()
                    assert row is not None
                    if row["breached"]:
                        raise _block_unbounded(
                            f"Paid spend cap previously breached ({row['breach_reason']})."
                        )
                    spent = float(row["spent_usd"])
                    reserved = float(row["reserved_usd"])
                    if spent + reserved + est > self.max_actual_cost_usd:
                        raise _block_unbounded(
                            "Spend cap exceeded: "
                            f"max_actual_cost_usd={self.max_actual_cost_usd}, "
                            f"spent={spent:.6f}, reserved={reserved:.6f}"
                        )
                    conn.execute(
                        "UPDATE ledger_state SET reserved_usd = reserved_usd + ? WHERE id = 1",
                        (est,),
                    )
                    conn.execute(
                        """
                        INSERT INTO reservations (
                            reservation_id, provider, model_id, billing,
                            reserved_usd, actual_usd, dispatched, status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, NULL, 0, 'reserved', ?, ?)
                        """,
                        (res_id, provider, model_id, billing, est, ts, ts),
                    )
                    conn.execute("COMMIT")
                    return SpendReservation(
                        reservation_id=res_id,
                        provider=provider,
                        model_id=model_id,
                        billing=billing,
                        reserved_usd=est,
                        dispatched=False,
                        status="reserved",
                    )
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

    async def mark_dispatched(self, reservation_id: str) -> None:
        """Atomically record dispatch intent right before outbound provider I/O."""
        if reservation_id.startswith("free_"):
            return
        ts = datetime.now(UTC).isoformat()
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT status, dispatched FROM reservations WHERE reservation_id = ?",
                        (reservation_id,),
                    ).fetchone()
                    if row is None:
                        raise _block_unbounded(
                            f"Cannot dispatch unknown reservation_id {reservation_id!r}."
                        )
                    if row["status"] != "reserved" or int(row["dispatched"]) != 0:
                        raise _block_unbounded(
                            f"Reservation {reservation_id!r} cannot transition to dispatched "
                            f"(status={row['status']!r}, dispatched={row['dispatched']})."
                        )
                    conn.execute(
                        "UPDATE reservations SET status = 'dispatched', dispatched = 1, "
                        "updated_at = ? WHERE reservation_id = ?",
                        (ts, reservation_id),
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

    def get_reservations(self, status: str | None = None) -> list[dict[str, Any]]:
        """Inspect persisted reservation records across processes."""
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM reservations ORDER BY created_at, reservation_id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM reservations WHERE status = ? "
                    "ORDER BY created_at, reservation_id",
                    (status,),
                ).fetchall()
        return [dict(r) for r in rows]

    async def recover_never_dispatched_reservations(self) -> list[str]:
        """Safely release ONLY reservations that never reached dispatch (dispatched=0)."""
        ts = datetime.now(UTC).isoformat()
        released_ids: list[str] = []
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    rows = conn.execute(
                        "SELECT reservation_id, reserved_usd FROM reservations "
                        "WHERE status = 'reserved' AND dispatched = 0"
                    ).fetchall()
                    total_release = sum(float(r["reserved_usd"]) for r in rows)
                    if rows:
                        ls = conn.execute(
                            "SELECT reserved_usd FROM ledger_state WHERE id = 1"
                        ).fetchone()
                        assert ls is not None
                        new_res = max(0.0, float(ls["reserved_usd"]) - total_release)
                        conn.execute(
                            "UPDATE ledger_state SET reserved_usd = ? WHERE id = 1",
                            (new_res,),
                        )
                        for r in rows:
                            rid = str(r["reservation_id"])
                            released_ids.append(rid)
                            conn.execute(
                                "UPDATE reservations SET status = 'released', actual_usd = 0.0, "
                                "updated_at = ? WHERE reservation_id = ?",
                                (ts, rid),
                            )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
        return released_ids

    async def reconcile_dispatched_reservation(
        self,
        reservation_id: str,
        *,
        actual_usd: float | None = None,
        assume_worst_case: bool = False,
    ) -> float:
        """Controlled recovery for an uncertain crash-interrupted dispatched reservation."""
        if actual_usd is None and not assume_worst_case:
            raise ValueError(
                "Cannot release dispatched reservation without actual_usd or "
                "assume_worst_case=True."
            )
        await self.reconcile(
            reservation_id,
            actual_usd,
            call_dispatched=True,
        )
        with self._connect() as conn:
            row = conn.execute(
                "SELECT actual_usd FROM reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            assert row is not None
            return float(row["actual_usd"])

    async def reconcile(
        self,
        reservation: SpendReservation | str,
        actual_usd: float | None = None,
        *,
        billing: BillingStatus = "paid",
        call_dispatched: bool | None = None,
        provider: str = "",
        model_id: str = "",
    ) -> None:
        """Atomically settle an exact reservation_id (never matches by dollar amount)."""
        reservation_id = (
            reservation.reservation_id
            if isinstance(reservation, SpendReservation)
            else str(reservation)
        )
        if not reservation_id.strip():
            raise ValueError("reconcile requires a non-empty reservation_id.")

        if actual_usd is not None and (
            not math.isfinite(actual_usd) or float(actual_usd) < 0.0
        ):
            raise ValueError(f"Invalid actual_usd settlement amount: {actual_usd!r}.")

        if reservation_id.startswith("free_"):
            if actual_usd is not None and float(actual_usd) > 0.0 and billing == "free":
                ts = datetime.now(UTC).isoformat()
                async with self._lock:
                    with self._connect() as conn:
                        conn.execute("BEGIN IMMEDIATE")
                        try:
                            conn.execute(
                                "UPDATE ledger_state SET spent_usd = spent_usd + ?, breached = 1, "
                                "breach_reason = ? WHERE id = 1",
                                (
                                    float(actual_usd),
                                    "free model reported unexpected charge "
                                    f"${float(actual_usd):.6f}",
                                ),
                            )
                            conn.execute(
                                "INSERT INTO spend_audit_events "
                                "(event, provider, model_id, detail_json, created_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    "free_tier_unexpected_cost",
                                    provider,
                                    model_id,
                                    json.dumps({"actual_usd": float(actual_usd)}),
                                    ts,
                                ),
                            )
                            conn.execute("COMMIT")
                        except BaseException:
                            conn.execute("ROLLBACK")
                            raise
            return

        ts = datetime.now(UTC).isoformat()
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    r_row = conn.execute(
                        "SELECT * FROM reservations WHERE reservation_id = ?",
                        (reservation_id,),
                    ).fetchone()
                    if r_row is None:
                        raise _block_unbounded(
                            f"Unknown reservation_id {reservation_id!r} cannot be reconciled."
                        )
                    if r_row["status"] in ("settled", "released"):
                        raise _block_unbounded(
                            f"Duplicate settlement rejected for reservation_id={reservation_id!r} "
                            f"(status={r_row['status']!r})."
                        )
                    if provider and r_row["provider"] != provider:
                        raise ValueError(
                            f"Settlement provider mismatch for {reservation_id!r}: "
                            f"expected {r_row['provider']!r}, got {provider!r}."
                        )
                    if model_id and r_row["model_id"] != model_id:
                        raise ValueError(
                            f"Settlement model_id mismatch for {reservation_id!r}: "
                            f"expected {r_row['model_id']!r}, got {model_id!r}."
                        )

                    res = float(r_row["reserved_usd"])
                    db_dispatched = bool(int(r_row["dispatched"]))
                    eff_dispatched = (
                        db_dispatched
                        if call_dispatched is None
                        else (db_dispatched or bool(call_dispatched))
                    )
                    if not eff_dispatched and actual_usd is not None and float(actual_usd) > 0.0:
                        raise ValueError(
                            "Non-dispatched reservation cannot settle non-zero actual_usd."
                        )

                    ls_row = conn.execute(
                        "SELECT spent_usd, reserved_usd, breached, breach_reason "
                        "FROM ledger_state WHERE id = 1"
                    ).fetchone()
                    assert ls_row is not None
                    new_reserved = max(0.0, float(ls_row["reserved_usd"]) - res)
                    new_spent = float(ls_row["spent_usd"])
                    breached = int(ls_row["breached"])
                    breach_reason = ls_row["breach_reason"]

                    eff_prov = provider or str(r_row["provider"])
                    eff_model = model_id or str(r_row["model_id"])
                    eff_billing = str(r_row["billing"] or billing)

                    if not eff_dispatched:
                        conn.execute(
                            "UPDATE reservations SET status = 'released', actual_usd = 0.0, "
                            "updated_at = ? WHERE reservation_id = ?",
                            (ts, reservation_id),
                        )
                    else:
                        if actual_usd is not None:
                            charge = float(actual_usd)
                        else:
                            charge = res
                            if eff_billing == "paid" and res > 0.0:
                                conn.execute(
                                    "INSERT INTO spend_audit_events "
                                    "(event, provider, model_id, detail_json, created_at) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (
                                        "missing_actual_cost_charged_reserved",
                                        eff_prov,
                                        eff_model,
                                        json.dumps(
                                            {"reservation_id": reservation_id, "charged_usd": res}
                                        ),
                                        ts,
                                    ),
                                )
                        conn.execute(
                            "UPDATE reservations SET status = 'settled', dispatched = 1, "
                            "actual_usd = ?, updated_at = ? WHERE reservation_id = ?",
                            (charge, ts, reservation_id),
                        )
                        new_spent += charge
                        if res > 0.0 and charge > res:
                            breached = 1
                            breach_reason = (
                                f"actual cost ${charge:.6f} exceeded "
                                f"reserved upper bound ${res:.6f}"
                            )
                            conn.execute(
                                "INSERT INTO spend_audit_events "
                                "(event, provider, model_id, detail_json, created_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    "actual_exceeded_reserved",
                                    eff_prov,
                                    eff_model,
                                    json.dumps(
                                        {
                                            "reservation_id": reservation_id,
                                            "reserved_usd": res,
                                            "actual_usd": charge,
                                        }
                                    ),
                                    ts,
                                ),
                            )
                        elif new_spent > self.max_actual_cost_usd:
                            breached = 1
                            breach_reason = (
                                f"spent ${new_spent:.6f} > "
                                f"max_actual_cost_usd ${self.max_actual_cost_usd:.6f}"
                            )
                            conn.execute(
                                "INSERT INTO spend_audit_events "
                                "(event, provider, model_id, detail_json, created_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (
                                    "spend_cap_breached",
                                    eff_prov,
                                    eff_model,
                                    json.dumps(
                                        {
                                            "reservation_id": reservation_id,
                                            "spent_usd": new_spent,
                                            "max_actual_cost_usd": self.max_actual_cost_usd,
                                        }
                                    ),
                                    ts,
                                ),
                            )

                    conn.execute(
                        """
                        UPDATE ledger_state
                        SET spent_usd = ?, reserved_usd = ?, breached = ?, breach_reason = ?
                        WHERE id = 1
                        """,
                        (new_spent, new_reserved, breached, breach_reason),
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise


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


def _tier_has_paid_usd_rates(tier_cfg: ModelTierConfig) -> bool:
    return any(
        val is not None and float(val) > 0.0
        for val in (
            tier_cfg.usd_per_1k_in,
            tier_cfg.usd_per_1k_out,
            tier_cfg.usd_per_1k_reasoning,
            tier_cfg.usd_per_image,
        )
    )


def attest_free_billing_for_tier(
    config: AppConfig,
    guard: PaidSpendGuard,
    *,
    tier: str,
    rpm: int,
    rpd: int,
    tpm: int,
    source_note: str,
    ttl_s: int | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    now: datetime | None = None,
) -> SignedBillingAttestation:
    """Validate catalogue/metadata and sign an operator_attested_free attestation."""
    tier_u = tier.strip().upper()
    if tier_u not in SUPPORTED_OPERATOR_TIERS:
        raise ValueError(
            f"Unsupported tier {tier!r}; supported tiers: {sorted(SUPPORTED_OPERATOR_TIERS)}."
        )
    tier_cfg = config.models.tiers.get(tier_u)
    if tier_cfg is None:
        raise ValueError(f"Tier {tier_u!r} is not configured in config/models.yaml.")
    if tier_cfg.provider == "mock":
        raise ValueError(f"Tier {tier_u!r} points to mock provider and cannot be live-attested.")
    if provider_override is not None and provider_override.strip() != tier_cfg.provider:
        raise ValueError(
            f"Provider mismatch for tier {tier_u}: expected {tier_cfg.provider!r}, "
            f"got {provider_override!r}."
        )
    if model_override is not None and model_override.strip() != tier_cfg.model_id:
        raise ValueError(
            f"Model ID mismatch for tier {tier_u}: expected {tier_cfg.model_id!r}, "
            f"got {model_override!r}."
        )

    if tier_cfg.billing == "paid" or _tier_has_paid_usd_rates(tier_cfg):
        raise ValueError(
            f"Refusing --free attestation for tier {tier_u} ({tier_cfg.provider}/"
            f"{tier_cfg.model_id}): configured model catalogue identifies it as paid."
        )
    for other_tier, other_cfg in config.models.tiers.items():
        if (
            other_cfg.provider == tier_cfg.provider
            and other_cfg.model_id == tier_cfg.model_id
            and (other_cfg.billing == "paid" or _tier_has_paid_usd_rates(other_cfg))
        ):
            raise ValueError(
                f"Refusing --free attestation for {tier_cfg.provider}/{tier_cfg.model_id}: "
                f"tier {other_tier} in configured model catalogue marks it as paid."
            )
    if tier_cfg.model_id.strip().lower() in KNOWN_PAID_MODEL_IDS:
        raise ValueError(
            f"Refusing --free attestation for {tier_cfg.provider}/{tier_cfg.model_id}: "
            "authoritative catalogue identifies this model as paid."
        )
    ledger_paid_reason = guard._has_paid_metadata_in_ledger(
        tier_cfg.provider, tier_cfg.model_id
    )
    if ledger_paid_reason is not None:
        raise ValueError(
            f"Refusing --free attestation for {tier_cfg.provider}/{tier_cfg.model_id}: "
            f"{ledger_paid_reason}."
        )

    if not source_note.strip():
        raise ValueError("--source verification note must be non-empty.")
    if int(rpm) <= 0 or int(rpd) <= 0 or int(tpm) <= 0:
        raise ValueError("Quota limits (--rpm, --rpd, --tpm) must all be positive integers.")

    eff_ttl = (
        int(ttl_s)
        if ttl_s is not None
        else int(getattr(config.policy, "operator_billing_ttl_s", DEFAULT_OPERATOR_BILLING_TTL_S))
    )
    if eff_ttl <= 0 or eff_ttl > guard.billing_max_expiry_horizon_s:
        raise ValueError(
            f"TTL seconds ({eff_ttl}) must be between 1 and "
            f"{guard.billing_max_expiry_horizon_s}."
        )

    key_bytes, _ = load_local_operator_key(required=True)
    assert key_bytes is not None
    cur_now = _normalize_dt(now or datetime.now(UTC))
    att = issue_signed_billing_attestation(
        attestation_id=f"att_b_{tier_u}_{uuid.uuid4().hex[:12]}",
        key_id=LOCAL_OPERATOR_KEY_ID,
        secret_key=key_bytes,
        tier=tier_u,
        provider=tier_cfg.provider,
        model_id=tier_cfg.model_id,
        source_note=source_note.strip(),
        free_rpm_limit=int(rpm),
        free_rpd_limit=int(rpd),
        free_tpm_limit=int(tpm),
        verified_at=cur_now,
        expires_at=cur_now + timedelta(seconds=eff_ttl),
    )
    guard.record_billing_attestation(att, expected_tier=tier_u, now=cur_now)
    return att

"""Provider interfaces, atomic call ledger (12AL), and paid-spend guard (12AI, AZ, F4)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from neuroroute.core.schemas import (
    ActualProviderCost,
    BillingStatus,
    ErrorCode,
    MockScenarioContext,
    NeuroRouteError,
    ProviderUsage,
)

if TYPE_CHECKING:
    from neuroroute.core.config import ModelTierConfig

SUPPORTED_UPPER_BOUND_PROVIDERS = frozenset({"openrouter", "groq", "gemini"})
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
_CONSERVATIVE_IMAGE_TOKENS = 765
_OPENAI_ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool", "developer"})
_OPENAI_ALLOWED_MSG_KEYS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls"})
_GEMINI_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
_GEMINI_ALLOWED_MSG_KEYS = frozenset({"role", "content"})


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


class GenerationCapabilityEvidence(BaseModel):
    """TTL-bounded operational generation capability evidence (separate from model listing)."""

    provider: str
    model_id: str
    capable: bool
    status: Literal["verified", "denied_or_unsupported"] = "verified"
    source: str
    verified_at: datetime
    expires_at: datetime
    reason: str = "ok"


class PricingVerificationEvidence(BaseModel):
    """Independently verified USD pricing & token limits for a specific live model."""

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


class InputTokenEstimate(BaseModel):
    """Provider-specific conservative input token bound (conservative estimate, not proof)."""

    tokens: int
    provider: str
    estimation_mode: Literal["conservative_byte_framing_estimate"] = (
        "conservative_byte_framing_estimate"
    )
    image_count: int = 0
    image_token_allowance: int = 0
    tool_schema_tokens: int = 0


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


def _block_unbounded(msg: str) -> NeuroRouteError:
    return NeuroRouteError(ErrorCode.PAID_PROVIDER_BLOCKED, msg, status_code=403)


def estimate_conservative_input_tokens(
    messages: list[dict[str, Any]],
    model_id: str = "",
    *,
    provider: str = "openrouter",
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    image_b64: str | None = None,
) -> InputTokenEstimate:
    """Compute a provider-specific conservative input token estimate.

    NOTE: This is an explicit conservative byte-level + framing estimate (NOT a claimed
    mathematical universal tokenizer proof across undisclosed third-party models). Unrecognized
    providers or unsupported message/content/tool structures fail closed.
    """
    _ = model_id
    prov = provider.strip().lower()
    if prov not in SUPPORTED_UPPER_BOUND_PROVIDERS:
        raise _block_unbounded(
            f"Unsupported provider '{provider}' for conservative input token estimation."
        )
    if not isinstance(messages, list) or not messages:
        raise _block_unbounded("Request messages must be a non-empty list.")

    total = 32
    image_count = 1 if image_b64 is not None else 0
    image_tokens = _CONSERVATIVE_IMAGE_TOKENS if image_b64 is not None else 0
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
        total += image_tokens
        return InputTokenEstimate(
            tokens=total,
            provider=prov,
            image_count=image_count,
            image_token_allowance=image_tokens,
            tool_schema_tokens=0,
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
                    image_count += 1
                    image_tokens += _CONSERVATIVE_IMAGE_TOKENS
                    total += _CONSERVATIVE_IMAGE_TOKENS + 16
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

    if image_b64 is not None:
        total += _CONSERVATIVE_IMAGE_TOKENS

    return InputTokenEstimate(
        tokens=total,
        provider=prov,
        image_count=image_count,
        image_token_allowance=image_tokens,
        tool_schema_tokens=tool_tokens,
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
    """Return conservative input token estimate for a supported provider request."""
    return estimate_conservative_input_tokens(
        messages,
        model_id=model_id,
        provider=provider,
        tools=tools,
        tool_choice=tool_choice,
        image_b64=image_b64,
    ).tokens


def _normalize_dt(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def validate_pricing_evidence(
    evidence: PricingVerificationEvidence,
    *,
    now: datetime | None = None,
    check_active_window: bool = True,
) -> None:
    """Validate pricing evidence source, units, currency, numbers, and timestamps."""
    if not evidence.provider.strip() or not evidence.model_id.strip():
        raise ValueError("Pricing verification requires non-empty provider and model_id.")
    src = evidence.source.strip().lower()
    if src not in TRUSTED_PRICING_SOURCES:
        raise ValueError(f"Untrusted pricing verification source: {evidence.source!r}.")
    if evidence.currency != "USD":
        raise ValueError(f"Pricing currency must be 'USD', got {evidence.currency!r}.")
    if evidence.pricing_units != "per_1k_tokens":
        raise ValueError(
            f"Pricing units must be 'per_1k_tokens', got {evidence.pricing_units!r}."
        )
    for fname, val in (
        ("usd_per_1k_in", evidence.usd_per_1k_in),
        ("usd_per_1k_out", evidence.usd_per_1k_out),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid {fname}={val!r}.")
    if evidence.usd_per_1k_reasoning is not None and (
        not math.isfinite(evidence.usd_per_1k_reasoning) or evidence.usd_per_1k_reasoning < 0.0
    ):
        raise ValueError(f"Invalid usd_per_1k_reasoning={evidence.usd_per_1k_reasoning!r}.")
    if evidence.usd_per_image is not None and (
        not math.isfinite(evidence.usd_per_image) or evidence.usd_per_image < 0.0
    ):
        raise ValueError(f"Invalid usd_per_image={evidence.usd_per_image!r}.")
    if evidence.max_input_tokens <= 0:
        raise ValueError("Pricing max_input_tokens must be > 0.")
    if evidence.max_output_tokens is not None and evidence.max_output_tokens <= 0:
        raise ValueError("Pricing max_output_tokens must be > 0 when provided.")

    v_at = _normalize_dt(evidence.verified_at)
    eff = _normalize_dt(evidence.effective_date)
    exp = _normalize_dt(evidence.expires_at)
    if exp <= v_at or exp <= eff:
        raise ValueError("Pricing expires_at must be after verified_at and effective_date.")
    if check_active_window:
        cur_now = _normalize_dt(now or datetime.now(UTC))
        if eff > cur_now:
            raise ValueError("Pricing evidence is not yet effective.")
        if exp <= cur_now:
            raise ValueError("Pricing evidence has expired.")


def compute_max_request_cost_usd(
    tier_cfg: ModelTierConfig,
    req: GenerationRequest,
    *,
    pricing_evidence: PricingVerificationEvidence | None = None,
    now: datetime | None = None,
) -> float:
    """Compute conservative worst-case USD request cost from verified pricing evidence.

    Fail-closed on:
    - unknown billing
    - unverified pricing evidence (YAML prices alone NEVER unlock paid dispatch)
    - mismatched provider/model_id, untrusted source, wrong units/currency, expired pricing
    - unsupported provider / unrecognized message/content/tool request structure
    - missing/exceeded max_input_tokens or max_output_tokens
    - missing explicit usd_per_1k_reasoning when reasoning tokens > 0 (never falls back to output)
    - missing usd_per_image when request contains image inputs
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
            f"No conservative upper-bound cost estimator exists for provider "
            f"'{tier_cfg.provider}' / model '{tier_cfg.model_id}'."
        )

    if pricing_evidence is None:
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' blocked: "
            "explicit PricingVerificationEvidence is required (YAML pricing alone is insufficient)."
        )

    if (
        pricing_evidence.provider != tier_cfg.provider
        or pricing_evidence.model_id != tier_cfg.model_id
    ):
        raise _block_unbounded(
            f"Pricing verification target mismatch: expected "
            f"({tier_cfg.provider}, {tier_cfg.model_id}), got "
            f"({pricing_evidence.provider}, {pricing_evidence.model_id})."
        )

    try:
        validate_pricing_evidence(pricing_evidence, now=now, check_active_window=True)
    except ValueError as exc:
        raise _block_unbounded(
            f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' has invalid/stale "
            f"pricing verification: {exc}"
        ) from exc

    usd_in = float(pricing_evidence.usd_per_1k_in)
    usd_out = float(pricing_evidence.usd_per_1k_out)

    est = estimate_conservative_input_tokens(
        req.messages,
        model_id=tier_cfg.model_id,
        provider=tier_cfg.provider,
        tools=req.tools,
        tool_choice=req.tool_choice,
        image_b64=req.image_b64,
    )

    eff_max_in = int(pricing_evidence.max_input_tokens)
    if tier_cfg.max_input_tokens is not None:
        if tier_cfg.max_input_tokens <= 0:
            raise _block_unbounded(
                f"Paid model '{tier_cfg.model_id}' has invalid tier max_input_tokens."
            )
        eff_max_in = min(eff_max_in, int(tier_cfg.max_input_tokens))

    if est.tokens > eff_max_in:
        raise _block_unbounded(
            f"Conservative input token estimate ({est.tokens}) exceeds model "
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
        (est.tokens / 1000.0) * usd_in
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
    """Transactional SQLite cross-process paid-spend, verification, and free-quota guard."""

    def __init__(
        self,
        allow_paid_providers: bool = False,
        max_actual_cost_usd: float = 0.0,
        *,
        spend_ledger_path: Path | None = None,
        shared_ledger_guaranteed: bool = True,
    ) -> None:
        self.allow_paid_providers = allow_paid_providers
        self.max_actual_cost_usd = max(0.0, float(max_actual_cost_usd))
        raw_path = str(spend_ledger_path).strip() if spend_ledger_path is not None else ""
        self._explicit_ledger_path = bool(raw_path) and raw_path.lower() != ":memory:"
        if not self._explicit_ledger_path:
            tmp_dir = Path(tempfile.mkdtemp(prefix="nr_spend_guard_"))
            self.ledger_path = tmp_dir / "spend_ledger.db"
        else:
            assert spend_ledger_path is not None
            self.ledger_path = Path(spend_ledger_path)
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.shared_ledger_guaranteed = shared_ledger_guaranteed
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
                    if "ledger_id" not in ls_cols:
                        conn.execute("ALTER TABLE ledger_state ADD COLUMN ledger_id TEXT")
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO ledger_state (
                            id, ledger_id, spent_usd, reserved_usd, breached, breach_reason
                        ) VALUES (1, ?, 0.0, 0.0, 0, NULL)
                        """,
                        (f"ldg_{uuid.uuid4().hex[:16]}",),
                    )
                    conn.execute(
                        """
                        UPDATE ledger_state SET ledger_id = ?
                        WHERE id = 1 AND (ledger_id IS NULL OR ledger_id = '')
                        """,
                        (f"ldg_{uuid.uuid4().hex[:16]}",),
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
                            verified_billing TEXT NOT NULL,
                            source TEXT NOT NULL,
                            verified_at TEXT NOT NULL,
                            expires_at TEXT NOT NULL,
                            free_rpm_limit INTEGER,
                            free_rpd_limit INTEGER,
                            free_tpm_limit INTEGER,
                            PRIMARY KEY (provider, model_id)
                        )
                        """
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
                            PRIMARY KEY (provider, model_id)
                        )
                        """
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
                            PRIMARY KEY (provider, model_id)
                        )
                        """
                    )
                return
            except sqlite3.OperationalError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def _check_shared_ledger_guaranteed(self) -> None:
        if not self._explicit_ledger_path:
            raise _block_unbounded(
                "Paid execution blocked: an explicit, persistent shared spend_ledger_path "
                "is required (no silent temp fallback)."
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

    def _read_state(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT ledger_id, spent_usd, reserved_usd, breached, breach_reason "
                "FROM ledger_state WHERE id = 1"
            ).fetchone()
            assert row is not None
            return {
                "ledger_id": str(row["ledger_id"] or ""),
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
                        provider, model_id, verified_billing, source, verified_at, expires_at,
                        free_rpm_limit, free_rpd_limit, free_tpm_limit
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def get_billing_verification(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect independent billing verification and freshness for a live model."""
        cur_now = _normalize_dt(now or datetime.now(UTC))
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT provider, model_id, verified_billing, source, verified_at, expires_at,
                       free_rpm_limit, free_rpd_limit, free_tpm_limit
                FROM billing_verifications
                WHERE provider = ? AND model_id = ?
                """,
                (provider, model_id),
            ).fetchone()
        if row is None:
            return {"verified": False, "expired": False, "reason": "no_verification_evidence"}
        if str(row["source"]).strip().lower() not in TRUSTED_BILLING_SOURCES:
            return {"verified": False, "expired": False, "reason": "untrusted_source"}
        expires = _normalize_dt(datetime.fromisoformat(row["expires_at"]))
        if expires <= cur_now:
            return {
                "verified": False,
                "expired": True,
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
            "source": row["source"],
            "verified_at": row["verified_at"],
            "expires_at": row["expires_at"],
            "free_rpm_limit": row["free_rpm_limit"],
            "free_rpd_limit": row["free_rpd_limit"],
            "free_tpm_limit": row["free_tpm_limit"],
            "reason": "ok",
        }

    def record_pricing_verification(self, evidence: PricingVerificationEvidence) -> None:
        """Persist independently verified model pricing into shared ledger."""
        validate_pricing_evidence(evidence, check_active_window=False)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO pricing_verifications (
                        provider, model_id, usd_per_1k_in, usd_per_1k_out,
                        usd_per_1k_reasoning, usd_per_image, currency, pricing_units,
                        max_input_tokens, max_output_tokens, source,
                        verified_at, effective_date, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evidence.provider,
                        evidence.model_id,
                        float(evidence.usd_per_1k_in),
                        float(evidence.usd_per_1k_out),
                        (
                            float(evidence.usd_per_1k_reasoning)
                            if evidence.usd_per_1k_reasoning is not None
                            else None
                        ),
                        (
                            float(evidence.usd_per_image)
                            if evidence.usd_per_image is not None
                            else None
                        ),
                        evidence.currency,
                        evidence.pricing_units,
                        int(evidence.max_input_tokens),
                        (
                            int(evidence.max_output_tokens)
                            if evidence.max_output_tokens is not None
                            else None
                        ),
                        evidence.source,
                        _normalize_dt(evidence.verified_at).isoformat(),
                        _normalize_dt(evidence.effective_date).isoformat(),
                        _normalize_dt(evidence.expires_at).isoformat(),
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
    ) -> PricingVerificationEvidence | None:
        """Return valid fresh PricingVerificationEvidence for exact (provider, model_id) or None."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT provider, model_id, usd_per_1k_in, usd_per_1k_out,
                       usd_per_1k_reasoning, usd_per_image, currency, pricing_units,
                       max_input_tokens, max_output_tokens, source,
                       verified_at, effective_date, expires_at
                FROM pricing_verifications
                WHERE provider = ? AND model_id = ?
                """,
                (provider, model_id),
            ).fetchone()
        if row is None:
            return None
        ev = PricingVerificationEvidence(
            provider=row["provider"],
            model_id=row["model_id"],
            usd_per_1k_in=float(row["usd_per_1k_in"]),
            usd_per_1k_out=float(row["usd_per_1k_out"]),
            usd_per_1k_reasoning=(
                float(row["usd_per_1k_reasoning"])
                if row["usd_per_1k_reasoning"] is not None
                else None
            ),
            usd_per_image=(
                float(row["usd_per_image"]) if row["usd_per_image"] is not None else None
            ),
            currency=row["currency"],
            pricing_units=row["pricing_units"],
            max_input_tokens=int(row["max_input_tokens"]),
            max_output_tokens=(
                int(row["max_output_tokens"]) if row["max_output_tokens"] is not None else None
            ),
            source=row["source"],
            verified_at=datetime.fromisoformat(row["verified_at"]),
            effective_date=datetime.fromisoformat(row["effective_date"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
        )
        try:
            validate_pricing_evidence(ev, now=now, check_active_window=True)
        except ValueError:
            return None
        return ev

    def get_pricing_verification(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect independent pricing verification and freshness for a live paid model."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pricing_verifications WHERE provider = ? AND model_id = ?",
                (provider, model_id),
            ).fetchone()
        if row is None:
            return {"verified": False, "reason": "no_pricing_evidence"}
        ev = PricingVerificationEvidence(
            provider=row["provider"],
            model_id=row["model_id"],
            usd_per_1k_in=float(row["usd_per_1k_in"]),
            usd_per_1k_out=float(row["usd_per_1k_out"]),
            usd_per_1k_reasoning=(
                float(row["usd_per_1k_reasoning"])
                if row["usd_per_1k_reasoning"] is not None
                else None
            ),
            usd_per_image=(
                float(row["usd_per_image"]) if row["usd_per_image"] is not None else None
            ),
            currency=row["currency"],
            pricing_units=row["pricing_units"],
            max_input_tokens=int(row["max_input_tokens"]),
            max_output_tokens=(
                int(row["max_output_tokens"]) if row["max_output_tokens"] is not None else None
            ),
            source=row["source"],
            verified_at=datetime.fromisoformat(row["verified_at"]),
            effective_date=datetime.fromisoformat(row["effective_date"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
        )
        try:
            validate_pricing_evidence(ev, now=now, check_active_window=True)
        except ValueError as exc:
            return {"verified": False, "reason": str(exc), "source": row["source"]}
        return {"verified": True, "reason": "ok", "evidence": ev}

    def record_generation_capability(self, evidence: GenerationCapabilityEvidence) -> None:
        """Persist TTL-bounded operational generation capability evidence (NOT list_models)."""
        if not evidence.provider.strip() or not evidence.model_id.strip():
            raise ValueError("Generation capability requires non-empty provider and model_id.")
        src = evidence.source.strip().lower()
        if src not in TRUSTED_CAPABILITY_SOURCES:
            raise ValueError(
                f"Untrusted generation capability source {evidence.source!r}; "
                "model listing cannot assert generation capability."
            )
        if _normalize_dt(evidence.expires_at) <= _normalize_dt(evidence.verified_at):
            raise ValueError("Generation capability expires_at must be after verified_at.")
        if not evidence.capable and evidence.status == "verified":
            raise ValueError("Cannot record status='verified' when capable=False.")
        if evidence.capable and evidence.status == "denied_or_unsupported":
            raise ValueError("Cannot record status='denied_or_unsupported' when capable=True.")

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO generation_capabilities (
                        provider, model_id, capable, status, source,
                        verified_at, expires_at, reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evidence.provider,
                        evidence.model_id,
                        1 if evidence.capable else 0,
                        evidence.status,
                        evidence.source,
                        _normalize_dt(evidence.verified_at).isoformat(),
                        _normalize_dt(evidence.expires_at).isoformat(),
                        evidence.reason,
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
        """Inspect whether generation capability is verified, denied, expired, or unverified."""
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
                       verified_at, expires_at, reason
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
        if str(row["source"]).strip().lower() not in TRUSTED_CAPABILITY_SOURCES:
            return {
                "verified": False,
                "capable": False,
                "status": "unverified",
                "expired": False,
                "source": row["source"],
                "reason": "untrusted_capability_source",
            }
        expires = _normalize_dt(datetime.fromisoformat(row["expires_at"]))
        if expires <= cur_now:
            return {
                "verified": False,
                "capable": False,
                "status": "expired",
                "expired": True,
                "source": row["source"],
                "verified_at": row["verified_at"],
                "expires_at": row["expires_at"],
                "reason": "generation_capability_expired",
            }
        is_cap = bool(int(row["capable"])) and row["status"] == "verified"
        if not is_cap:
            return {
                "verified": False,
                "capable": False,
                "status": "denied_or_unsupported",
                "expired": False,
                "source": row["source"],
                "verified_at": row["verified_at"],
                "expires_at": row["expires_at"],
                "reason": row["reason"] or "denied_or_unsupported",
            }
        return {
            "verified": True,
            "capable": True,
            "status": "verified",
            "expired": False,
            "source": row["source"],
            "verified_at": row["verified_at"],
            "expires_at": row["expires_at"],
            "reason": row["reason"] or "ok",
        }

    def check_free_billing_eligible(
        self,
        provider: str,
        model_id: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Verify live free-tier eligibility using independent fresh evidence."""
        if provider == "mock":
            return {"verified": True, "source": "mock_local"}
        info = self.get_billing_verification(provider, model_id, now=now)
        if not info.get("verified"):
            raise _block_unbounded(
                f"Model '{model_id}' on live provider '{provider}' has billing='free' "
                "in config without valid independent billing verification "
                f"({info.get('reason')})."
            )
        if info.get("verified_billing") != "free":
            raise _block_unbounded(
                f"Independent billing verification for '{provider}/{model_id}' reports "
                f"'{info.get('verified_billing')}', not 'free'."
            )
        return info

    async def check_and_consume_free_quota(
        self,
        provider: str,
        model_id: str,
        *,
        rpm_limit: int | None = None,
        rpd_limit: int | None = None,
        tpm_limit: int | None = None,
        estimated_tokens: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Enforce free-tier RPM, RPD, and TPM quotas atomically across processes."""
        if provider == "mock":
            return
        if tpm_limit is not None:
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

    def _validate_paid_request(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None,
        *,
        now: datetime | None = None,
    ) -> float:
        if provider == "mock":
            return 0.0

        if billing == "free":
            self.check_free_billing_eligible(provider, model_id, now=now)
            return 0.0

        if billing != "paid":
            raise _block_unbounded(
                f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                "and is blocked even when allow_paid_providers=true."
            )

        self._check_shared_ledger_guaranteed()

        if not self.allow_paid_providers or self.max_actual_cost_usd <= 0.0:
            raise _block_unbounded(
                f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                "and is blocked. Enable allow_paid_providers with nonzero max_actual_cost_usd."
            )

        p_info = self.get_pricing_verification(provider, model_id, now=now)
        if not p_info.get("verified"):
            raise _block_unbounded(
                f"Paid model '{model_id}' on provider '{provider}' blocked without verified "
                f"PricingVerificationEvidence ({p_info.get('reason')})."
            )

        if (
            estimated_cost_usd is None
            or not math.isfinite(estimated_cost_usd)
            or estimated_cost_usd <= 0.0
        ):
            raise _block_unbounded(
                f"Paid model '{model_id}' on provider '{provider}' missing positive "
                "upper-bound USD estimate."
            )
        return float(estimated_cost_usd)

    async def check_policy(
        self,
        provider: str,
        model_id: str,
        billing: BillingStatus,
        estimated_cost_usd: float | None = None,
        *,
        now: datetime | None = None,
    ) -> float:
        """Validate billing/pricing verification, shared ledger guarantee, and headroom."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd, now=now)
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
        now: datetime | None = None,
    ) -> SpendReservation:
        """Atomically verify eligibility and reserve worst-case USD with unique reservation_id."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd, now=now)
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

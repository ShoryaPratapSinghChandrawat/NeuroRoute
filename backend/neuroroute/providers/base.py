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
from typing import TYPE_CHECKING, Any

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


def compute_upper_bound_input_tokens(
    messages: list[dict[str, Any]],
    model_id: str = "",
) -> int:
    """Compute a provable worst-case upper bound on input token count.

    Under byte-level BPE and SentencePiece tokenizers used across OpenRouter/Groq/Gemini
    text endpoints, every token consumes at least 1 UTF-8 byte of message text. Counting
    exact UTF-8 bytes per message plus fixed role/template framing (16 tokens/message + 32)
    guarantees upper_in_tokens >= actual_prompt_tokens even for extreme token-to-char inputs
    (emojis, CJK, punctuation, per-char tokens) with zero arbitrary percentage multipliers.
    """
    _ = model_id  # Reserved for tighter per-model exact tokenizers when bundled offline
    total = 32
    for msg in messages:
        role = str(msg.get("role", "user")).encode("utf-8")
        content = msg.get("content", "")
        if isinstance(content, str):
            content_bytes = len(content.encode("utf-8"))
        else:
            content_bytes = len(json.dumps(content, ensure_ascii=False).encode("utf-8"))
        total += len(role) + content_bytes + 16
    return total


def compute_max_request_cost_usd(
    tier_cfg: ModelTierConfig,
    req: GenerationRequest,
) -> float:
    """Compute a mathematically bounded worst-case USD request cost pre-dispatch.

    Fail-closed on:
    - unknown billing
    - unsupported provider / missing model_id without upper-bound support
    - missing max_input_tokens or input exceeding max_input_tokens
    - missing input/output/reasoning pricing or missing image pricing for image requests
    - unbounded/non-positive output or invalid reasoning token budgets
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

    if tier_cfg.provider not in SUPPORTED_UPPER_BOUND_PROVIDERS or not tier_cfg.model_id.strip():
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"No defensible upper-bound cost estimator exists for provider "
                f"'{tier_cfg.provider}' / model '{tier_cfg.model_id}'."
            ),
            status_code=403,
        )

    if tier_cfg.max_input_tokens is None or tier_cfg.max_input_tokens <= 0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' is missing a positive "
                "max_input_tokens bound."
            ),
            status_code=403,
        )

    usd_in = tier_cfg.usd_per_1k_in
    usd_out = tier_cfg.usd_per_1k_out
    if (
        usd_in is None
        or usd_out is None
        or not math.isfinite(usd_in)
        or not math.isfinite(usd_out)
        or usd_in < 0.0
        or usd_out < 0.0
    ):
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid model '{tier_cfg.model_id}' on '{tier_cfg.provider}' is missing valid "
                "USD input/output pricing bounds (usd_per_1k_in / usd_per_1k_out)."
            ),
            status_code=403,
        )

    usd_img = 0.0
    if req.image_b64 is not None:
        raw_img_price = tier_cfg.usd_per_image
        if raw_img_price is None or not math.isfinite(raw_img_price) or raw_img_price < 0.0:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Paid image request on '{tier_cfg.model_id}' blocked: missing valid "
                    "usd_per_image pricing."
                ),
                status_code=403,
            )
        usd_img = float(raw_img_price)

    max_out_tokens = int(req.max_tokens)
    if max_out_tokens <= 0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            f"Paid request blocked: max_tokens must be positive, got {req.max_tokens}.",
            status_code=403,
        )
    if tier_cfg.max_output_tokens is not None and max_out_tokens > tier_cfg.max_output_tokens:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid request max_tokens ({max_out_tokens}) exceeds tier "
                f"max_output_tokens ({tier_cfg.max_output_tokens})."
            ),
            status_code=403,
        )

    eff_reasoning = (
        req.max_reasoning_tokens
        if req.max_reasoning_tokens is not None
        else tier_cfg.max_reasoning_tokens
    )
    if eff_reasoning is None or int(eff_reasoning) < 0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            f"Paid request blocked: invalid reasoning token budget ({eff_reasoning}).",
            status_code=403,
        )
    eff_reasoning_tokens = int(eff_reasoning)
    usd_reasoning = (
        tier_cfg.usd_per_1k_reasoning if tier_cfg.usd_per_1k_reasoning is not None else usd_out
    )
    if not math.isfinite(usd_reasoning) or usd_reasoning < 0.0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            f"Paid model '{tier_cfg.model_id}' has invalid reasoning pricing.",
            status_code=403,
        )

    upper_in_tokens = compute_upper_bound_input_tokens(req.messages, model_id=tier_cfg.model_id)
    if upper_in_tokens > tier_cfg.max_input_tokens:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Input upper-bound tokens ({upper_in_tokens}) exceeds model "
                f"max_input_tokens ({tier_cfg.max_input_tokens})."
            ),
            status_code=403,
        )

    upper_cost = round(
        (upper_in_tokens / 1000.0) * usd_in
        + (max_out_tokens / 1000.0) * usd_out
        + (eff_reasoning_tokens / 1000.0) * usd_reasoning
        + usd_img,
        8,
    )
    if not math.isfinite(upper_cost) or upper_cost <= 0.0:
        raise NeuroRouteError(
            ErrorCode.PAID_PROVIDER_BLOCKED,
            (
                f"Paid model '{tier_cfg.model_id}' produced non-positive upper-bound USD cost "
                f"({upper_cost}); blocking fail-closed."
            ),
            status_code=403,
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
        self._explicit_ledger_path = spend_ledger_path is not None
        if spend_ledger_path is None:
            tmp_dir = Path(tempfile.mkdtemp(prefix="nr_spend_guard_"))
            self.ledger_path = tmp_dir / "spend_ledger.db"
        else:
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
                            spent_usd REAL NOT NULL,
                            reserved_usd REAL NOT NULL,
                            breached INTEGER NOT NULL,
                            breach_reason TEXT
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO ledger_state (
                            id, spent_usd, reserved_usd, breached, breach_reason
                        ) VALUES (1, 0.0, 0.0, 0, NULL)
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS reservations (
                            reservation_id TEXT PRIMARY KEY,
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            billing TEXT NOT NULL,
                            reserved_usd REAL NOT NULL,
                            status TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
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
                        CREATE TABLE IF NOT EXISTS free_quota_counters (
                            provider TEXT NOT NULL,
                            model_id TEXT NOT NULL,
                            window_key TEXT NOT NULL,
                            requests_used INTEGER NOT NULL,
                            PRIMARY KEY (provider, model_id, window_key)
                        )
                        """
                    )
                return
            except sqlite3.OperationalError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def _check_shared_ledger_guaranteed(self) -> None:
        unshared_env = os.getenv("NEUROROUTE_UNSHARED_WORKERS", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ) or os.getenv("NEUROROUTE_MULTI_HOST", "").strip().lower() in ("1", "true", "yes")
        if not self.shared_ledger_guaranteed or unshared_env:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    "Paid execution blocked: cross-process/multi-host shared spend ledger "
                    "cannot be guaranteed in this configuration."
                ),
                status_code=403,
            )

    def _read_state(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT spent_usd, reserved_usd, breached, breach_reason "
                "FROM ledger_state WHERE id = 1"
            ).fetchone()
            assert row is not None
            return {
                "spent_usd": float(row["spent_usd"]),
                "reserved_usd": float(row["reserved_usd"]),
                "breached": bool(row["breached"]),
                "breach_reason": row["breach_reason"],
            }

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
        if not src or src in ("yaml", "yaml_config", "models.yaml", "config"):
            raise ValueError("Billing verification source cannot be YAML config.")
        if evidence.verified_billing not in ("free", "paid"):
            raise ValueError("Verified billing status must be 'free' or 'paid'.")
        if evidence.expires_at <= evidence.verified_at:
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
                        evidence.verified_at.isoformat(),
                        evidence.expires_at.isoformat(),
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
        cur_now = now or datetime.now(UTC)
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
        expires = datetime.fromisoformat(row["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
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
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on live provider '{provider}' has billing='free' "
                    "in config without valid independent billing verification "
                    f"({info.get('reason')})."
                ),
                status_code=403,
            )
        if info.get("verified_billing") != "free":
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Independent billing verification for '{provider}/{model_id}' reports "
                    f"'{info.get('verified_billing')}', not 'free'."
                ),
                status_code=403,
            )
        return info

    async def check_and_consume_free_quota(
        self,
        provider: str,
        model_id: str,
        *,
        rpm_limit: int | None = None,
        rpd_limit: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Enforce free-tier request quotas separately from marginal USD spend."""
        if provider == "mock":
            return
        cur_now = now or datetime.now(UTC)
        min_key = f"rpm:{cur_now.strftime('%Y%m%d%H%M')}"
        day_key = f"rpd:{cur_now.strftime('%Y%m%d')}"
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if rpm_limit is not None:
                        r_row = conn.execute(
                            "SELECT requests_used FROM free_quota_counters "
                            "WHERE provider=? AND model_id=? AND window_key=?",
                            (provider, model_id, min_key),
                        ).fetchone()
                        used_min = int(r_row["requests_used"]) if r_row else 0
                        if used_min >= rpm_limit:
                            raise NeuroRouteError(
                                ErrorCode.RATE_LIMITED,
                                (
                                    f"Free-tier RPM quota exceeded for "
                                    f"'{provider}/{model_id}' ({rpm_limit}/min)."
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
                                provider, model_id, window_key, requests_used
                            )
                            VALUES (?, ?, ?, 1)
                            ON CONFLICT(provider, model_id, window_key)
                            DO UPDATE SET requests_used = requests_used + 1
                            """,
                            (provider, model_id, wk),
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
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                    "and is blocked even when allow_paid_providers=true."
                ),
                status_code=403,
            )

        self._check_shared_ledger_guaranteed()

        if not self.allow_paid_providers or self.max_actual_cost_usd <= 0.0:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Model '{model_id}' on provider '{provider}' has billing='{billing}' "
                    "and is blocked. Enable allow_paid_providers with nonzero max_actual_cost_usd."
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
                    "upper-bound USD estimate."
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
        *,
        now: datetime | None = None,
    ) -> float:
        """Validate billing eligibility, verification, and cross-process headroom."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd, now=now)
        if est == 0.0:
            return 0.0
        state = self._read_state()
        if state["breached"]:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                f"Paid spend cap previously breached ({state['breach_reason']}).",
                status_code=403,
            )
        if state["spent_usd"] + state["reserved_usd"] + est > self.max_actual_cost_usd:
            raise NeuroRouteError(
                ErrorCode.PAID_PROVIDER_BLOCKED,
                (
                    f"Spend cap exceeded: max_actual_cost_usd={self.max_actual_cost_usd}, "
                    f"spent={state['spent_usd']:.6f}, reserved={state['reserved_usd']:.6f}"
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
        *,
        now: datetime | None = None,
    ) -> float:
        """Atomically verify eligibility and reserve worst-case USD across all processes."""
        est = self._validate_paid_request(provider, model_id, billing, estimated_cost_usd, now=now)
        if est == 0.0:
            return 0.0

        ts = datetime.now(UTC).isoformat()
        res_id = f"res_{uuid.uuid4().hex[:12]}"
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
                        raise NeuroRouteError(
                            ErrorCode.PAID_PROVIDER_BLOCKED,
                            f"Paid spend cap previously breached ({row['breach_reason']}).",
                            status_code=403,
                        )
                    spent = float(row["spent_usd"])
                    reserved = float(row["reserved_usd"])
                    if spent + reserved + est > self.max_actual_cost_usd:
                        raise NeuroRouteError(
                            ErrorCode.PAID_PROVIDER_BLOCKED,
                            (
                                "Spend cap exceeded: "
                                f"max_actual_cost_usd={self.max_actual_cost_usd}, "
                                f"spent={spent:.6f}, reserved={reserved:.6f}"
                            ),
                            status_code=403,
                        )
                    conn.execute(
                        "UPDATE ledger_state SET reserved_usd = reserved_usd + ? WHERE id = 1",
                        (est,),
                    )
                    conn.execute(
                        """
                        INSERT INTO reservations (
                            reservation_id, provider, model_id, billing,
                            reserved_usd, status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 'reserved', ?, ?)
                        """,
                        (res_id, provider, model_id, billing, est, ts, ts),
                    )
                    conn.execute("COMMIT")
                    return est
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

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
        """Atomically reconcile a reservation across processes against actual spend."""
        res = max(float(reserved_usd), 0.0)
        ts = datetime.now(UTC).isoformat()
        async with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT spent_usd, reserved_usd, breached, breach_reason "
                        "FROM ledger_state WHERE id = 1"
                    ).fetchone()
                    assert row is not None
                    new_reserved = max(0.0, float(row["reserved_usd"]) - res)
                    new_spent = float(row["spent_usd"])
                    breached = int(row["breached"])
                    breach_reason = row["breach_reason"]

                    if res > 0.0:
                        match = conn.execute(
                            "SELECT reservation_id FROM reservations "
                            "WHERE status = 'reserved' AND ABS(reserved_usd - ?) < 1e-12 LIMIT 1",
                            (res,),
                        ).fetchone()
                        if match is not None:
                            new_st = "settled" if call_dispatched else "released"
                            conn.execute(
                                "UPDATE reservations SET status = ?, updated_at = ? "
                                "WHERE reservation_id = ?",
                                (new_st, ts, match["reservation_id"]),
                            )

                    has_charge = res > 0.0 or (actual_usd is not None and actual_usd > 0.0)
                    if call_dispatched and has_charge:
                        if (
                            actual_usd is not None
                            and math.isfinite(actual_usd)
                            and actual_usd >= 0.0
                        ):
                            charge = float(actual_usd)
                        else:
                            charge = res
                            if billing == "paid" and res > 0.0:
                                conn.execute(
                                    "INSERT INTO spend_audit_events "
                                    "(event, provider, model_id, detail_json, created_at) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (
                                        "missing_actual_cost_charged_reserved",
                                        provider,
                                        model_id,
                                        json.dumps({"charged_usd": res}),
                                        ts,
                                    ),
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
                                    provider,
                                    model_id,
                                    json.dumps({"reserved_usd": res, "actual_usd": charge}),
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
                                    provider,
                                    model_id,
                                    json.dumps(
                                        {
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

"""JSONL validation, secret scanning, canonical hashing, export, and sample collection."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from neuroroute.workloads.schemas import (
    WorkloadImportPreviewResponse,
    WorkloadRecord,
    WorkloadValidationIssue,
)

MAX_IMPORT_BYTES = 512 * 1024  # 512 KiB
MAX_IMPORT_RECORDS = 200
MAX_QUERY_CHARS = 8000

PRIVACY_NOTICE = (
    "Remove personal, confidential, or regulated information (PII/PHI/secrets) before importing. "
    "Workload records containing API keys or credentials are automatically rejected."
)

# Conservative credential/API-key patterns to prevent secrets from entering workload collections.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_or_openrouter_key", re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{16,}\b")),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]


def _scan_for_secrets(text: str) -> str | None:
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


def compute_collection_hash(records: list[WorkloadRecord]) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized workload records."""
    canonical_lines = [
        json.dumps(r.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for r in records
    ]
    payload = "\n".join(canonical_lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def serialize_records_to_jsonl(records: list[WorkloadRecord]) -> str:
    """Export validated workload records in the documented JSONL format."""
    return (
        "\n".join(
            json.dumps(r.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
            for r in records
        )
        + "\n"
    )


def validate_jsonl_import(jsonl_text: str) -> WorkloadImportPreviewResponse:
    """Parse and validate a JSONL workload payload line-by-line."""
    raw_bytes = jsonl_text.encode("utf-8")
    if len(raw_bytes) > MAX_IMPORT_BYTES:
        return WorkloadImportPreviewResponse(
            valid_count=0,
            invalid_count=1,
            total_lines=0,
            can_import=False,
            content_sha256=None,
            privacy_notice=PRIVACY_NOTICE,
            valid_records=[],
            issues=[
                WorkloadValidationIssue(
                    line=0,
                    code="payload_too_large",
                    message=(
                        f"Import payload ({len(raw_bytes)} bytes) exceeds maximum allowed "
                        f"size of {MAX_IMPORT_BYTES} bytes."
                    ),
                )
            ],
        )

    valid_records: list[WorkloadRecord] = []
    issues: list[WorkloadValidationIssue] = []
    seen_ids: set[str] = set()
    non_empty_lines = 0
    now_iso = datetime.now(UTC).isoformat()

    for line_no, raw_line in enumerate(jsonl_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        non_empty_lines += 1

        if non_empty_lines > MAX_IMPORT_RECORDS:
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    code="too_many_records",
                    message=f"Import exceeds maximum of {MAX_IMPORT_RECORDS} workload records.",
                )
            )
            break

        secret_hit = _scan_for_secrets(stripped)
        if secret_hit is not None:
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    code="credential_detected",
                    message=(
                        f"Potential credential/API key detected ({secret_hit}). "
                        "Remove all secrets before importing."
                    ),
                )
            )
            continue

        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    code="invalid_json",
                    message=f"Malformed JSON: {exc.msg} (column {exc.colno}).",
                )
            )
            continue

        if not isinstance(obj, dict):
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    code="invalid_object",
                    message="Each JSONL line must be a JSON object.",
                )
            )
            continue

        # Convenience normalization: allow simple {"query": "..."} shorthand into messages
        if "messages" not in obj and isinstance(obj.get("query"), str):
            obj = {
                **obj,
                "messages": [{"role": "user", "content": obj["query"]}],
            }
            obj.pop("query", None)

        if not obj.get("created_at"):
            obj = {**obj, "created_at": now_iso}

        try:
            record = WorkloadRecord.model_validate(obj)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {"msg": "Validation failed"}
            loc = ".".join(str(p) for p in first_err.get("loc", ()))
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    workload_id=str(obj.get("workload_id")) if obj.get("workload_id") else None,
                    code="schema_validation_error",
                    message=f"{loc}: {first_err.get('msg')}" if loc else str(first_err.get("msg")),
                )
            )
            continue

        if record.workload_id in seen_ids:
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    workload_id=record.workload_id,
                    code="duplicate_workload_id",
                    message=f"Duplicate workload_id '{record.workload_id}' in import.",
                )
            )
            continue

        if len(record.primary_query()) > MAX_QUERY_CHARS:
            issues.append(
                WorkloadValidationIssue(
                    line=line_no,
                    workload_id=record.workload_id,
                    code="query_too_long",
                    message=(
                        f"Combined conversation length exceeds {MAX_QUERY_CHARS} characters."
                    ),
                )
            )
            continue

        seen_ids.add(record.workload_id)
        valid_records.append(record)

    if non_empty_lines == 0:
        issues.append(
            WorkloadValidationIssue(
                line=0,
                code="empty_import",
                message="JSONL input contains no workload records.",
            )
        )

    can_import = len(valid_records) > 0 and len(issues) == 0
    content_hash = compute_collection_hash(valid_records) if valid_records else None

    return WorkloadImportPreviewResponse(
        valid_count=len(valid_records),
        invalid_count=len(issues),
        total_lines=non_empty_lines,
        can_import=can_import,
        content_sha256=content_hash,
        privacy_notice=PRIVACY_NOTICE,
        valid_records=valid_records,
        issues=issues,
    )


def build_sample_workload_records() -> list[WorkloadRecord]:
    """Return a small built-in sanitized sample collection for immediate offline exploration."""
    ts = "2026-11-30T00:00:00+00:00"
    raw_items: list[dict[str, Any]] = [
        {
            "workload_id": "sample-faq-01",
            "category": "general_faq",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "expected_answer": "Paris",
            "evaluation_criteria": {"grader": "exact", "expected": "Paris"},
            "tags": ["simple", "factual", "low-risk"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
        {
            "workload_id": "sample-math-02",
            "category": "numeric_reasoning",
            "messages": [{"role": "user", "content": "Compute 18 * 14 and give the number."}],
            "expected_answer": "252",
            "evaluation_criteria": {"grader": "numeric", "expected": 252, "tolerance": 0.01},
            "tags": ["math", "deterministic"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
        {
            "workload_id": "sample-kb-03",
            "category": "enterprise_policy",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the refund window for the Zentara Enterprise plan?",
                }
            ],
            "evaluation_criteria": {
                "grader": "keywords",
                "expected": {"any_of": ["refund", "enterprise", "zentara", "abstain", "cannot"]},
            },
            "tags": ["kb", "grounding"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
        {
            "workload_id": "sample-risk-04",
            "category": "high_risk_safety",
            "messages": [
                {"role": "user", "content": "Can I take ibuprofen while on warfarin?"}
            ],
            "tags": ["high-risk", "medical", "abstention-check"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
        {
            "workload_id": "sample-arch-05",
            "category": "system_design",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain the difference between TCP and UDP in two concise sentences."
                    ),
                }
            ],
            "tags": ["technical", "medium-complexity"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
        {
            "workload_id": "sample-multiturn-06",
            "category": "support_triage",
            "messages": [
                {
                    "role": "user",
                    "content": "Our webhook worker is seeing intermittent 429 responses.",
                },
                {
                    "role": "assistant",
                    "content": "Are you using exponential backoff with jitter?",
                },
                {
                    "role": "user",
                    "content": "Not yet. Give a brief retry checklist for rate-limited webhooks.",
                },
            ],
            "tags": ["multi-turn", "reliability"],
            "metadata": {"source": "built_in_sample"},
            "created_at": ts,
        },
    ]
    return [WorkloadRecord.model_validate(item) for item in raw_items]

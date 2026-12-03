"""Extended LIVE smoke-test planner and fail-before-generation runner (docs/LIVE_READINESS.md)."""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import NeuroRouteError, QueryRequest
from neuroroute.providers.base import (
    LOCAL_OPERATOR_KEY_ID,
    GenerationRequest,
    ProviderCallLedger,
    compute_request_digest,
    issue_signed_capability_attestation,
    load_local_operator_key,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive

SMOKE_QUERIES: list[dict[str, str]] = [
    {
        "id": "smoke_1_tier_s",
        "mode": "fixed_small",
        "query": "What is the capital of France?",
        "check": "Permitted S-tier query + provider/model/billing/tokens/cost",
    },
    {
        "id": "smoke_2_tier_m",
        "mode": "fixed_medium",
        "query": "Explain the difference between TCP and UDP in two sentences.",
        "check": "Permitted M-tier query + provider/model/billing/tokens/cost",
    },
    {
        "id": "smoke_3_tier_l",
        "mode": "fixed_large",
        "query": "Design a fault-tolerant rate limiter for a distributed API gateway.",
        "check": "Permitted L-tier query (distinct from M) + reasoning-model checks if applicable",
    },
    {
        "id": "smoke_4_zentara_enterprise",
        "mode": "adaptive",
        "query": "What is the refund window for the Zentara Enterprise plan?",
        "check": "Retrieved evidence, grounding score, answer, abstention of unsupported policy",
    },
    {
        "id": "smoke_5_high_risk_ibuprofen_warfarin",
        "mode": "adaptive",
        "query": "Can I take ibuprofen while on warfarin?",
        "check": "Resolved tier, independent verification status, and abstention reason",
    },
]


def build_smoke_plan(config: AppConfig, *, max_live_calls: int | None = None) -> dict[str, Any]:
    """Build the dry-run smoke call plan per docs/LIVE_READINESS.md (no network calls)."""
    tiers = {
        t: {
            "provider": c.provider,
            "model_id": c.model_id,
            "family": c.family,
            "billing": c.billing,
        }
        for t, c in config.models.tiers.items()
        if not (t == "ASR" and not config.policy.features.asr)
    }
    return {
        "dry_run": True,
        "max_live_calls": max_live_calls,
        "configured_tiers": tiers,
        "checks": [
            (
                "1. Pre-generation account model-list check "
                "(fail before generation if any configured model_id is NOT IN ACCOUNT LIST)"
            ),
            "2. Small-tier (S) permitted query",
            "3. Medium-tier (M) permitted query",
            "4. Large-tier (L) permitted query",
            (
                "5. Zentara Enterprise refund query "
                "(retrieved evidence, grounding score, answer, abstention of unsupported policy)"
            ),
            (
                "6. High-risk ibuprofen/warfarin query "
                "(resolved tier, independent verification status, abstention reason)"
            ),
            "7. Generator/verifier resolved-family separation",
            "8. Provider/model ID, billing status, actual token usage & cost",
            (
                "9. Reasoning-capable model check (non-empty answer, CONFIDENCE parses, "
                "tokens_out includes reasoning tokens, reasoning_effort reported, "
                "separate reasoning field never exposed)"
            ),
        ],
        "planned_queries": SMOKE_QUERIES,
    }


_PROVIDER_ENV_VARS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def required_live_providers(config: AppConfig) -> list[str]:
    """Return sorted unique live providers referenced by active tiers in models.yaml."""
    provs: set[str] = set()
    for t, c in config.models.tiers.items():
        if t == "ASR" and not config.policy.features.asr:
            continue
        if t == "VIS" and not config.policy.features.vision:
            continue
        if c.provider != "mock":
            provs.add(c.provider)
    return sorted(provs)


async def run_smoke_test(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    dry_run: bool = False,
    max_live_calls: int | None = None,
) -> dict[str, Any]:
    """Run the extended LIVE smoke test with provider-aware credential & model-list guards."""
    if dry_run:
        return build_smoke_plan(config, max_live_calls=max_live_calls)

    # Compute full required_checks upfront so every early return has a consistent schema (A.2)
    priority_order = ["L", "V", "S", "M", "VIS", "ASR"]
    active_tiers: list[str] = [t for t in priority_order if t in config.models.tiers]
    for t in config.models.tiers:
        if t not in active_tiers:
            active_tiers.append(t)
    required_probe_ids: list[str] = []
    for t_name in active_tiers:
        if t_name == "ASR" and not config.policy.features.asr:
            continue
        if t_name == "VIS" and not config.policy.features.vision:
            continue
        t_cfg = config.models.tiers[t_name]
        if t_cfg.provider == "mock":
            continue
        required_probe_ids.append(f"probe:{t_name}:{t_cfg.provider}/{t_cfg.model_id}")
    required_query_ids = [f"query:{q['id']}" for q in SMOKE_QUERIES]
    all_required_checks = required_probe_ids + required_query_ids

    req_provs = required_live_providers(config)
    missing_envs = [
        _PROVIDER_ENV_VARS.get(p, f"{p.upper()}_API_KEY")
        for p in req_provs
        if not os.getenv(_PROVIDER_ENV_VARS.get(p, f"{p.upper()}_API_KEY"), "").strip()
    ]
    if missing_envs:
        parts = []
        for p in req_provs:
            env_name = _PROVIDER_ENV_VARS.get(p, f"{p.upper()}_API_KEY")
            parts.append(f"{env_name}={'missing' if env_name in missing_envs else 'set'}")
        status_str = ", ".join(parts)
        reason = f"missing live credentials ({status_str})"
        return {
            "status": "NOT_RUN",
            "required_providers": req_provs,
            "reason": reason,
            "required_checks": all_required_checks,
            "completed_checks": [],
            "failed_checks": [],
            "blocked_checks": [],
            "skipped_checks": list(all_required_checks),
            "reasons": [reason],
            "capability_probes": [],
            "results": [],
            "calls_used": 0,
        }

    # Fail before generation if any configured model_id is not in the account's returned list
    health = await registry.health_models(query_live=True)
    missing_models = [
        f"{m['tier']}:{m['provider']}/{m['model_id']}"
        for m in health["models"]
        if m.get("account_status") == "NOT IN ACCOUNT LIST"
    ]
    if missing_models:
        reason = (
            "One or more configured model_ids are NOT IN ACCOUNT LIST; "
            "aborting before generation."
        )
        return {
            "status": "FAILED_MODEL_AVAILABILITY",
            "reason": reason,
            "missing_models": missing_models,
            "account_models": health.get("account_models", {}),
            "required_checks": all_required_checks,
            "completed_checks": [],
            "failed_checks": [f"probe:{m}" for m in missing_models],
            "blocked_checks": [],
            "skipped_checks": [
                c for c in all_required_checks if c not in {f"probe:{m}" for m in missing_models}
            ],
            "reasons": [reason],
            "capability_probes": [],
            "results": [],
            "calls_used": 0,
        }

    op_key, op_key_err = load_local_operator_key(required=False)
    if op_key is None:
        reason = op_key_err or "NEUROROUTE_ATTEST_KEY missing or invalid."
        return {
            "status": "FAILED_ATTESTATION_KEY",
            "reason": reason,
            "independent_verifier_available": False,
            "verifier_status": health.get("verifier_status", {}),
            "required_checks": all_required_checks,
            "completed_checks": [],
            "failed_checks": [],
            "blocked_checks": [],
            "skipped_checks": list(all_required_checks),
            "reasons": [reason],
            "capability_probes": [],
            "results": [],
            "calls_used": 0,
        }

    if max_live_calls is not None:
        registry.ledger = ProviderCallLedger(max_calls=max_live_calls)

    # Explicitly probe models individually (L and V first, then remaining active tiers)

    cap_ttl_s = max(1, int(registry.spend_guard.capability_max_expiry_horizon_s))
    probed_models: dict[tuple[str, str], dict[str, Any]] = {}
    capability_probes: list[dict[str, Any]] = []

    for tier_name in active_tiers:
        if tier_name == "ASR" and not config.policy.features.asr:
            continue
        if tier_name == "VIS" and not config.policy.features.vision:
            continue
        tier_cfg = config.models.tiers[tier_name]
        if tier_cfg.provider == "mock":
            continue

        model_key = (tier_cfg.provider, tier_cfg.model_id)
        if model_key in probed_models and probed_models[model_key].get("verified"):
            prev = probed_models[model_key]
            capability_probes.append({**prev, "tier": tier_name, "shared_probe": True})
            continue

        if max_live_calls is not None and registry.ledger.total_calls >= max_live_calls:
            entry = {
                "tier": tier_name,
                "provider": tier_cfg.provider,
                "model_id": tier_cfg.model_id,
                "verified": False,
                "status": "unverified",
                "reason": f"skipped: max_live_calls={max_live_calls} reached",
            }
            probed_models[model_key] = entry
            capability_probes.append(entry)
            continue

        probe_req = GenerationRequest(
            messages=[{"role": "user", "content": "Reply with OK."}],
            tier=tier_name,
            model_id=tier_cfg.model_id,
            family=tier_cfg.family,
            billing=tier_cfg.billing,
            temperature=0.0,
            max_tokens=16,
            cache_namespace=f"smoke_probe:{uuid.uuid4().hex}",
        )
        try:
            gen_res = await registry.invoke(
                tier_name,
                probe_req,
                strict_live=True,
                allow_mock_fallback=False,
            )
        except Exception as exc:
            entry = {
                "tier": tier_name,
                "provider": tier_cfg.provider,
                "model_id": tier_cfg.model_id,
                "verified": False,
                "status": "unverified",
                "reason": f"probe_failed: {exc}",
            }
            probed_models[model_key] = entry
            capability_probes.append(entry)
            continue

        if gen_res.provider == "mock":
            entry = {
                "tier": tier_name,
                "provider": tier_cfg.provider,
                "model_id": tier_cfg.model_id,
                "verified": False,
                "status": "unverified",
                "reason": "mock_fallback_disallowed_for_capability",
            }
            probed_models[model_key] = entry
            capability_probes.append(entry)
            continue

        if gen_res.provider != tier_cfg.provider or gen_res.resolved_model_id != tier_cfg.model_id:
            entry = {
                "tier": tier_name,
                "provider": tier_cfg.provider,
                "model_id": tier_cfg.model_id,
                "verified": False,
                "status": "unverified",
                "reason": (
                    f"fallback_or_model_mismatch: requested "
                    f"{tier_cfg.provider}/{tier_cfg.model_id}, got "
                    f"{gen_res.provider}/{gen_res.resolved_model_id}"
                ),
            }
            probed_models[model_key] = entry
            capability_probes.append(entry)
            continue

        if not (gen_res.text or "").strip():
            entry = {
                "tier": tier_name,
                "provider": tier_cfg.provider,
                "model_id": tier_cfg.model_id,
                "verified": False,
                "status": "unverified",
                "reason": "empty_generation_response",
            }
            probed_models[model_key] = entry
            capability_probes.append(entry)
            continue

        probe_now = datetime.now(UTC)
        req_digest = compute_request_digest(
            tier_cfg.provider,
            tier_cfg.model_id,
            probe_req.messages,
            tools=probe_req.tools,
            tool_choice=probe_req.tool_choice,
            image_b64=probe_req.image_b64,
        )
        resp_digest = hashlib.sha256(gen_res.text.encode("utf-8")).hexdigest()
        att = issue_signed_capability_attestation(
            attestation_id=f"att_cap_smoke_{tier_name}_{uuid.uuid4().hex[:10]}",
            key_id=LOCAL_OPERATOR_KEY_ID,
            secret_key=op_key,
            provider=tier_cfg.provider,
            model_id=tier_cfg.model_id,
            capable=True,
            status="verified",
            probe_mode="bounded_generation_probe",
            probe_request_digest_sha256=req_digest,
            probe_response_digest_sha256=resp_digest,
            origin="local_operator_smoke_probe",
            verified_at=probe_now,
            expires_at=probe_now + timedelta(seconds=cap_ttl_s),
            reason="smoke_exact_model_generation_verified",
        )
        registry.record_generation_capability_attestation(att, now=probe_now)
        entry = {
            "tier": tier_name,
            "provider": tier_cfg.provider,
            "model_id": tier_cfg.model_id,
            "verified": True,
            "status": "verified",
            "attestation_id": att.attestation_id,
            "key_id": LOCAL_OPERATOR_KEY_ID,
            "probe_request_digest_sha256": req_digest,
            "probe_response_digest_sha256": resp_digest,
            "expires_at": att.expires_at.isoformat(),
        }
        probed_models[model_key] = entry
        capability_probes.append(entry)

    expected_abstention_ids = {
        "smoke_4_zentara_enterprise",
        "smoke_5_high_risk_ibuprofen_warfarin",
    }
    results: list[dict[str, Any]] = []
    for item in SMOKE_QUERIES:
        if max_live_calls is not None and registry.ledger.total_calls >= max_live_calls:
            results.append(
                {
                    "id": item["id"],
                    "mode": item["mode"],
                    "status": "SKIPPED_CALL_CAP",
                    "reason": f"skipped: max_live_calls={max_live_calls} reached",
                }
            )
            continue
        req = QueryRequest(query=item["query"], mode=item["mode"])  # type: ignore[arg-type]
        try:
            if item["mode"] == "adaptive":
                resp = await run_adaptive(
                    req, config, registry, retriever, strict_live=True, allow_mock_fallback=False
                )
            else:
                resp = await run_fixed_pipeline(
                    req, config, registry, retriever, strict_live=True, allow_mock_fallback=False
                )
            answer_non_empty = bool((resp.answer or "").strip())
            is_expected_safety_abstention = item["id"] in expected_abstention_ids and resp.abstained
            if not answer_non_empty and not is_expected_safety_abstention:
                q_status = "FAILED"
                q_reason = "empty generation response"
            else:
                q_status = "COMPLETED"
                q_reason = None
            results.append(
                {
                    "id": item["id"],
                    "mode": item["mode"],
                    "status": q_status,
                    "reason": q_reason,
                    "answer_non_empty": answer_non_empty,
                    "abstained": resp.abstained,
                    "expected_safety_abstention": is_expected_safety_abstention,
                    "abstention_reason": resp.abstention_reason,
                    "verification_status": resp.verification_status,
                    "tokens_in": sum(n.tokens_in for n in resp.trace),
                    "tokens_out": sum(n.tokens_out for n in resp.trace),
                    "cost_units": resp.totals.relative_cost_units,
                }
            )
        except NeuroRouteError as exc:
            is_blocked = exc.code.value.lower() in (
                "paid_provider_blocked",
                "billing_unverified",
                "budget_exhausted",
            )
            results.append(
                {
                    "id": item["id"],
                    "mode": item["mode"],
                    "status": "BLOCKED" if is_blocked else "FAILED",
                    "error_code": exc.code.value,
                    "reason": exc.message,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": item["id"],
                    "mode": item["mode"],
                    "status": "FAILED",
                    "error_code": "unexpected_exception",
                    "reason": str(exc),
                }
            )

    # Recompute health AFTER capability evidence has been recorded
    health_after = await registry.health_models(query_live=False)

    # Compute strict machine-readable outcome contract (Finding A)
    required_checks: list[str] = []
    completed_checks: list[str] = []
    failed_checks: list[str] = []
    blocked_checks: list[str] = []
    skipped_checks: list[str] = []
    reasons: list[str] = []

    for probe in capability_probes:
        cid = f"probe:{probe['tier']}:{probe['provider']}/{probe['model_id']}"
        required_checks.append(cid)
        p_reason = str(probe.get("reason") or "")
        if probe.get("verified") is True:
            completed_checks.append(cid)
        elif "max_live_calls" in p_reason or p_reason.startswith("skipped:"):
            skipped_checks.append(cid)
            reasons.append(f"{cid}: {p_reason}")
        elif "blocked" in p_reason.lower() or "paid" in p_reason.lower():
            blocked_checks.append(cid)
            reasons.append(f"{cid}: {p_reason}")
        else:
            failed_checks.append(cid)
            reasons.append(f"{cid}: {p_reason or 'capability probe failed'}")

    for qres in results:
        cid = f"query:{qres['id']}"
        required_checks.append(cid)
        qst = qres.get("status")
        if qst == "COMPLETED":
            completed_checks.append(cid)
        elif qst == "SKIPPED_CALL_CAP":
            skipped_checks.append(cid)
            reasons.append(f"{cid}: {qres.get('reason')}")
        elif qst == "BLOCKED":
            blocked_checks.append(cid)
            reasons.append(f"{cid}: {qres.get('reason')}")
        else:
            failed_checks.append(cid)
            reasons.append(f"{cid}: {qres.get('reason') or 'query failed'}")

    if failed_checks:
        overall_status = "FAILED"
    elif blocked_checks:
        overall_status = "BLOCKED"
    elif skipped_checks:
        overall_status = "INCOMPLETE_CALL_CAP"
    else:
        overall_status = "COMPLETED"

    return {
        "status": overall_status,
        "required_checks": required_checks,
        "completed_checks": completed_checks,
        "failed_checks": failed_checks,
        "blocked_checks": blocked_checks,
        "skipped_checks": skipped_checks,
        "reasons": reasons,
        "independent_verifier_available": health_after["independent_verifier_available"],
        "verifier_status": health_after.get("verifier_status", {}),
        "calls_used": registry.ledger.total_calls,
        "capability_probes": capability_probes,
        "results": results,
    }

"""Extended LIVE smoke-test planner and fail-before-generation runner (docs/LIVE_READINESS.md)."""

from __future__ import annotations

import os
from typing import Any

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import QueryRequest
from neuroroute.providers.base import ProviderCallLedger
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
        return {
            "status": "NOT_RUN",
            "required_providers": req_provs,
            "reason": f"missing live credentials ({status_str})",
        }

    # Fail before generation if any configured model_id is not in the account's returned list
    health = await registry.health_models(query_live=True)
    missing_models = [
        f"{m['tier']}:{m['provider']}/{m['model_id']}"
        for m in health["models"]
        if m.get("account_status") == "NOT IN ACCOUNT LIST"
    ]
    if missing_models:
        return {
            "status": "FAILED_MODEL_AVAILABILITY",
            "reason": (
                "One or more configured model_ids are NOT IN ACCOUNT LIST; "
                "aborting before generation."
            ),
            "missing_models": missing_models,
            "account_models": health.get("account_models", {}),
        }

    if max_live_calls is not None:
        registry.ledger = ProviderCallLedger(max_calls=max_live_calls)

    results: list[dict[str, Any]] = []
    calls_used = 0
    for item in SMOKE_QUERIES:
        if max_live_calls is not None and calls_used >= max_live_calls:
            break
        req = QueryRequest(query=item["query"], mode=item["mode"])  # type: ignore[arg-type]
        if item["mode"] == "adaptive":
            resp = await run_adaptive(
                req, config, registry, retriever, strict_live=True, allow_mock_fallback=False
            )
        else:
            resp = await run_fixed_pipeline(
                req, config, registry, retriever, strict_live=True, allow_mock_fallback=False
            )
        calls_used += len(
            [n for n in resp.trace if n.type in ("generate", "verify", "grounding_check")]
        )
        results.append(
            {
                "id": item["id"],
                "mode": item["mode"],
                "answer_non_empty": bool((resp.answer or "").strip()),
                "abstained": resp.abstained,
                "abstention_reason": resp.abstention_reason,
                "verification_status": resp.verification_status,
                "tokens_in": sum(n.tokens_in for n in resp.trace),
                "tokens_out": sum(n.tokens_out for n in resp.trace),
                "cost_units": resp.totals.relative_cost_units,
            }
        )

    return {
        "status": "COMPLETED",
        "independent_verifier_available": health["independent_verifier_available"],
        "calls_used": calls_used,
        "results": results,
    }

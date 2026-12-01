"""Components registry exposing models, retriever, and tools (Section 5.7)."""

from __future__ import annotations

from typing import Any

from neuroroute.core.config import AppConfig
from neuroroute.providers.registry import ProviderRegistry


def list_components(config: AppConfig, registry: ProviderRegistry) -> list[dict[str, Any]]:
    """Return metadata for all registered computational components."""
    items: list[dict[str, Any]] = []

    for tier_name in ("S", "M", "L", "V", "VIS", "ASR"):
        if tier_name == "VIS" and not config.policy.features.vision:
            continue
        if tier_name == "ASR" and not config.policy.features.asr:
            continue
        cfg = registry.resolve_tier_config(tier_name)
        items.append(
            {
                "id": f"llm:{tier_name}",
                "kind": "model",
                "tier": tier_name,
                "provider": cfg.provider,
                "model_id": cfg.model_id,
                "family": cfg.family,
                "billing": cfg.billing,
                "capabilities": cfg.capabilities,
                "cost_units_per_1k_in": cfg.cost_units_per_1k_in,
                "cost_units_per_1k_out": cfg.cost_units_per_1k_out,
            }
        )

    items.extend(
        [
            {
                "id": "retriever:zentara_kb",
                "kind": "retriever",
                "collection": config.retrieval.collection_name,
                "cost_units_fixed": config.policy.fixed_costs.retrieve,
                "top_k": config.retrieval.top_k,
                "tau_kb": config.retrieval.tau_kb,
            },
            {
                "id": "tool:calculator",
                "kind": "tool",
                "description": "Safe AST-based numeric, percentage, and unit calculator.",
                "cost_units_fixed": config.policy.fixed_costs.calculator,
            },
            {
                "id": "tool:date_math",
                "kind": "tool",
                "description": "Deterministic date arithmetic tool.",
                "cost_units_fixed": config.policy.fixed_costs.date_math,
            },
        ]
    )
    return items

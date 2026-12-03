"""Vision extraction component using tier VIS (Phase 2 Task 4, 12AF)."""

from __future__ import annotations

import re
import time

from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import MockScenarioContext, NodeResult
from neuroroute.providers.base import GenerationRequest
from neuroroute.providers.registry import ProviderRegistry

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


async def run_vision_extract(
    registry: ProviderRegistry,
    cost_meter: CostMeter,
    *,
    node_id: str,
    query: str,
    image_b64: str,
    cache_namespace: str = "default",
    strict_live: bool = False,
    allow_mock_fallback: bool = True,
    scenario_context: MockScenarioContext | None = None,
) -> NodeResult:
    """Send an image to tier VIS and return structured description, text, and numbers."""
    messages = [
        {
            "role": "system",
            "content": (
                "Extract a concise factual description, any visible text, and any numbers "
                "from the attached image."
            ),
        },
        {"role": "user", "content": f"Image query: {query}"},
    ]
    t0 = time.perf_counter()
    req = GenerationRequest(
        messages=messages,
        tier="VIS",
        image_b64=image_b64,
        cache_namespace=cache_namespace,
        scenario_context=scenario_context,
    )
    res = await registry.invoke(
        "VIS",
        req,
        strict_live=strict_live,
        allow_mock_fallback=allow_mock_fallback,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    _, tier_cfg = registry.get("VIS", strict_live=strict_live)
    token_cu = cost_meter.llm_cost_units(res.tokens_in, res.tokens_out, tier_cfg)
    image_cu = cost_meter.fixed_component_cost("vision", units=1.0)
    total_cu = round(token_cu + image_cu, 6)

    extracted_numbers = _NUM_RE.findall(res.text)
    node = NodeResult(
        node_id=node_id,
        type="vision_extract",
        component="llm:VIS",
        status="done",
        output={
            "description": res.text.strip(),
            "extracted_text": res.text.strip(),
            "numbers": extracted_numbers,
        },
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        cost_units=total_cu,
        actual_provider_cost=res.actual_provider_cost,
        cache_hit=res.cache_hit,
        original_inference_latency_ms=res.original_inference_latency_ms,
        cache_lookup_latency_ms=res.cache_lookup_latency_ms,
        node_wall_clock_ms=wall_ms,
        provider=res.provider,
        resolved_model_id=res.resolved_model_id,
        resolved_model_family=res.resolved_model_family,
        billing=res.billing,
    )
    return cost_meter.apply_cache_hit_accounting(node)

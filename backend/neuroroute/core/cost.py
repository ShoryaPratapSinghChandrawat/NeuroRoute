"""Cost and latency metering for NeuroRoute (Section 4, 6, 12G, 12AE)."""

from __future__ import annotations

from collections import defaultdict

from neuroroute.core.config import FixedCostsConfig, ModelTierConfig
from neuroroute.core.schemas import (
    ActualProviderCost,
    NodeResult,
    PlanNode,
    ProviderUsage,
    QueryTotals,
)


class CostMeter:
    """Computes relative cost units, cache-hit avoided cost, and DAG critical-path latencies."""

    def __init__(self, fixed_costs: FixedCostsConfig | None = None) -> None:
        self.fixed_costs = fixed_costs or FixedCostsConfig()

    @staticmethod
    def llm_cost_units(
        tokens_in: int,
        tokens_out: int,
        tier_cfg: ModelTierConfig,
    ) -> float:
        """Calculate relative Cost Units for an LLM call."""
        in_cost = (max(tokens_in, 0) / 1000.0) * tier_cfg.cost_units_per_1k_in
        out_cost = (max(tokens_out, 0) / 1000.0) * tier_cfg.cost_units_per_1k_out
        return round(in_cost + out_cost, 6)

    def fixed_component_cost(self, component_type: str, units: float = 1.0) -> float:
        """Calculate fixed Cost Units for retrieval, tools, vision, or ASR."""
        mapping = {
            "retrieve": self.fixed_costs.retrieve,
            "calculator": self.fixed_costs.calculator,
            "date_math": self.fixed_costs.date_math,
            "vision": self.fixed_costs.vision_per_image,
            "asr": self.fixed_costs.asr_per_second,
        }
        return round(mapping.get(component_type, 0.0) * max(units, 0.0), 6)

    @staticmethod
    def apply_cache_hit_accounting(node: NodeResult) -> NodeResult:
        """Ensure cache hits record actual_provider_cost=0, notional cost_units kept,
        and avoided_cost_units=cost_units (Section 6, 12AE)."""
        if node.cache_hit:
            node.avoided_cost_units = node.cost_units
            node.actual_provider_cost = ActualProviderCost(amount=0.0, currency="USD")
        else:
            node.avoided_cost_units = 0.0
        return node

    @staticmethod
    def critical_path_latency_ms(
        nodes: list[PlanNode],
        results_by_id: dict[str, NodeResult],
    ) -> float:
        """Compute critical-path latency (longest path) across a DAG using original
        uncached inference latencies (Section 6, 12G)."""
        if not nodes:
            return 0.0

        node_map = {n.id: n for n in nodes}
        memo: dict[str, float] = {}

        def longest_to(node_id: str) -> float:
            if node_id in memo:
                return memo[node_id]
            res = results_by_id.get(node_id)
            own = res.original_inference_latency_ms if res is not None else 0.0
            plan_node = node_map.get(node_id)
            deps = plan_node.depends_on if plan_node is not None else []
            dep_max = max((longest_to(d) for d in deps if d in node_map), default=0.0)
            memo[node_id] = dep_max + own
            return memo[node_id]

        return round(max((longest_to(n.id) for n in nodes), default=0.0), 3)

    def summarize(
        self,
        trace: list[NodeResult],
        request_wall_clock_ms: float,
        attempt_dags: list[list[PlanNode]] | None = None,
        provider_usage: dict[str, ProviderUsage] | None = None,
    ) -> QueryTotals:
        """Aggregate totals from a trace of NodeResults (Section 6, 12G, 12AE)."""
        results_by_id = {r.node_id: r for r in trace}

        relative_cost = round(sum(r.cost_units for r in trace), 6)
        avoided_cost = round(sum(r.avoided_cost_units for r in trace), 6)
        tokens_in = sum(r.tokens_in for r in trace)
        tokens_out = sum(r.tokens_out for r in trace)
        sum_wall = round(sum(r.node_wall_clock_ms for r in trace), 3)
        cache_hits = sum(1 for r in trace if r.cache_hit)
        model_types = (
            "generate",
            "verify",
            "grounding_check",
            "self_consistency",
            "vision_extract",
        )
        n_model_calls = sum(
            1 for r in trace if r.type in model_types and r.provider not in (None, "local")
        )

        # Combine actual_provider_cost only if all non-null currencies match (12AM)
        currencies: set[str] = set()
        actual_sum = 0.0
        has_actual = False
        for r in trace:
            if r.actual_provider_cost is not None:
                has_actual = True
                currencies.add(r.actual_provider_cost.currency)
                actual_sum += r.actual_provider_cost.amount
        if has_actual and len(currencies) == 1:
            actual_cost: ActualProviderCost | None = ActualProviderCost(
                amount=round(actual_sum, 6),
                currency=next(iter(currencies)),
            )
        else:
            actual_cost = None

        # Per-attempt critical-path latency
        if attempt_dags:
            attempt_cps = [
                self.critical_path_latency_ms(dag, results_by_id) for dag in attempt_dags
            ]
        else:
            # Fallback: sum original inference latencies as single attempt
            attempt_cps = (
                [round(sum(r.original_inference_latency_ms for r in trace), 3)] if trace else []
            )

        accumulated_attempt_ms = round(sum(attempt_cps), 3)

        # Aggregate provider usage if not explicitly passed
        usage: dict[str, ProviderUsage] = {}
        if provider_usage is not None:
            usage = provider_usage
        else:
            by_prov: dict[str, ProviderUsage] = defaultdict(ProviderUsage)
            for r in trace:
                if r.provider:
                    u = by_prov[r.provider]
                    u.requests += 1
                    u.tokens_in += r.tokens_in
                    u.tokens_out += r.tokens_out
            usage = dict(by_prov)

        return QueryTotals(
            relative_cost_units=relative_cost,
            actual_provider_cost=actual_cost,
            avoided_cost_units=avoided_cost,
            request_wall_clock_ms=round(request_wall_clock_ms, 3),
            attempt_critical_path_latency_ms=attempt_cps,
            accumulated_attempt_latency_ms=accumulated_attempt_ms,
            sum_node_wall_clock_ms=sum_wall,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            n_model_calls=n_model_calls,
            cache_hits=cache_hits,
            provider_usage=usage,
        )

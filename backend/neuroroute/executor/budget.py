"""Atomic per-request BudgetTracker enforcing explicit BudgetSpec limits (12D, 12AU).

No max_steps or ambiguous step counter.
"""

from __future__ import annotations

import asyncio
import time

from neuroroute.core.schemas import BudgetSpec, ErrorCode, NeuroRouteError


class BudgetTracker:
    """Tracks and atomically reserves nodes, model calls, tool calls, escalations,
    cost units, and request deadline."""

    def __init__(self, spec: BudgetSpec) -> None:
        self.spec = spec
        self._lock = asyncio.Lock()
        self._start_time = time.monotonic()
        self.nodes_used: int = 0
        self.model_calls_used: int = 0
        self.tool_calls_used: int = 0
        self.escalations_used: int = 0
        self.cost_units_used: float = 0.0
        self._cost_units_reserved: float = 0.0

    def elapsed_ms(self) -> float:
        return (time.monotonic() - self._start_time) * 1000.0

    def remaining_ms(self) -> float:
        return max(0.0, float(self.spec.max_latency_ms) - self.elapsed_ms())

    async def reserve_node(
        self,
        *,
        is_model_call: bool = False,
        is_tool_call: bool = False,
        estimated_cost_units: float = 0.0,
    ) -> float:
        """Atomically reserve budget before scheduling a node."""
        async with self._lock:
            if self.elapsed_ms() >= self.spec.max_latency_ms:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"Request latency deadline exceeded ({self.spec.max_latency_ms} ms).",
                    status_code=429,
                )
            if self.nodes_used + 1 > self.spec.max_total_nodes:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"max_total_nodes ({self.spec.max_total_nodes}) exhausted.",
                    status_code=429,
                )
            if is_model_call and self.model_calls_used + 1 > self.spec.max_model_calls:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"max_model_calls ({self.spec.max_model_calls}) exhausted.",
                    status_code=429,
                )
            if is_tool_call and self.tool_calls_used + 1 > self.spec.max_tool_calls:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"max_tool_calls ({self.spec.max_tool_calls}) exhausted.",
                    status_code=429,
                )
            est = max(0.0, estimated_cost_units)
            if self.cost_units_used + self._cost_units_reserved + est > self.spec.max_cost_units:
                raise NeuroRouteError(
                    ErrorCode.BUDGET_EXHAUSTED,
                    f"max_cost_units ({self.spec.max_cost_units}) exhausted.",
                    status_code=429,
                )
            self.nodes_used += 1
            if is_model_call:
                self.model_calls_used += 1
            if is_tool_call:
                self.tool_calls_used += 1
            self._cost_units_reserved += est
            return est

    async def reconcile_cost(self, reserved_cu: float, actual_cu: float) -> None:
        """Reconcile estimated cost reservation against actual node cost."""
        async with self._lock:
            self._cost_units_reserved = max(0.0, self._cost_units_reserved - max(reserved_cu, 0.0))
            self.cost_units_used = round(self.cost_units_used + max(actual_cu, 0.0), 6)

    async def reserve_escalation(self) -> bool:
        """Atomically reserve one escalation transition. Returns False if limit reached."""
        async with self._lock:
            if self.escalations_used >= self.spec.max_escalations:
                return False
            if self.elapsed_ms() >= self.spec.max_latency_ms:
                return False
            self.escalations_used += 1
            return True

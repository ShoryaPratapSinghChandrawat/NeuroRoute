"""Topological DAG layer scheduler for parallel execution (Section 5.3)."""

from __future__ import annotations

from neuroroute.core.schemas import PlanNode


def topological_layers(nodes: list[PlanNode]) -> list[list[PlanNode]]:
    """Group DAG nodes into topological layers where nodes in each layer are independent."""
    remaining = {n.id: n for n in nodes}
    completed: set[str] = set()
    layers: list[list[PlanNode]] = []

    while remaining:
        ready = [
            node
            for node in remaining.values()
            if all(dep in completed or dep not in remaining for dep in node.depends_on)
        ]
        if not ready:
            raise ValueError("Cycle detected in ExecutionPlan DAG.")
        layers.append(ready)
        for node in ready:
            completed.add(node.id)
            del remaining[node.id]

    return layers

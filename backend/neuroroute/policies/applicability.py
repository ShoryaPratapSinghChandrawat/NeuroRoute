"""Explicit Policy Parameter Applicability Matrix across NeuroRoute routing strategies."""

from __future__ import annotations

from typing import Any

from neuroroute.core.schemas import PublicMode

# Grounded directly in router/complexity.py, router/planner.py, executor/budget.py,
# executor/confidence.py, executor/escalation.py, baselines/fixed.py, baselines/static_rules.py.
POLICY_APPLICABILITY_MATRIX: dict[str, dict[PublicMode, dict[str, Any]]] = {
    "tau_route": {
        "adaptive": {
            "consumed": True,
            "component": "router.complexity.estimate",
            "effect": "Selects initial predicted tier (S/M/L) per risk level.",
        },
        "static_rules": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: static_rules uses deterministic keyword/length heuristics.",
        },
        "fixed_small": {"consumed": False, "component": "none", "effect": "Ignored: fixed tier S."},
        "fixed_medium": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed tier M.",
        },
        "fixed_large": {"consumed": False, "component": "none", "effect": "Ignored: fixed tier L."},
        "fixed_max": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed max pipeline.",
        },
    },
    "tau_accept": {
        "adaptive": {
            "consumed": True,
            "component": "router.planner & executor.confidence",
            "effect": "Controls confidence acceptance threshold and escalation trigger.",
        },
        "static_rules": {
            "consumed": True,
            "component": "executor.confidence",
            "effect": "Used in post-generation confidence evaluation.",
        },
        "fixed_small": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Low-risk tau_accept used for confidence check.",
        },
        "fixed_medium": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Low-risk tau_accept used for confidence check.",
        },
        "fixed_large": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Low-risk tau_accept used for confidence check.",
        },
        "fixed_max": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Low-risk tau_accept used for confidence check.",
        },
    },
    "tau_abstain": {
        "adaptive": {
            "consumed": True,
            "component": "executor.escalation",
            "effect": "Triggers abstention when best confidence score < tau_abstain.",
        },
        "static_rules": {
            "consumed": True,
            "component": "baselines.static_rules",
            "effect": "Triggers abstention when confidence score < tau_abstain.",
        },
        "fixed_small": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Triggers abstention when confidence score < tau_abstain.",
        },
        "fixed_medium": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Triggers abstention when confidence score < tau_abstain.",
        },
        "fixed_large": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Triggers abstention when confidence score < tau_abstain.",
        },
        "fixed_max": {
            "consumed": True,
            "component": "baselines.fixed",
            "effect": "Triggers abstention when confidence score < tau_abstain.",
        },
    },
    "epsilon": {
        "adaptive": {
            "consumed": True,
            "component": "executor.escalation",
            "effect": "Stops escalation when marginal confidence gain < epsilon.",
        },
        "static_rules": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: static_rules does not run an escalation ladder.",
        },
        "fixed_small": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipelines do not run an escalation ladder.",
        },
        "fixed_medium": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipelines do not run an escalation ladder.",
        },
        "fixed_large": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipelines do not run an escalation ladder.",
        },
        "fixed_max": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipelines do not run an escalation ladder.",
        },
    },
    "tau_kb": {
        "adaptive": {
            "consumed": True,
            "component": "router.complexity.estimate",
            "effect": "Triggers hybrid KB retrieval when kb_affinity >= tau_kb.",
        },
        "static_rules": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: static_rules uses keyword rules for retrieval.",
        },
        "fixed_small": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipeline.",
        },
        "fixed_medium": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipeline.",
        },
        "fixed_large": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: fixed pipeline.",
        },
        "fixed_max": {"consumed": False, "component": "none", "effect": "Ignored: fixed pipeline."},
    },
    "self_consistency_k": {
        "adaptive": {
            "consumed": True,
            "component": "executor.escalation",
            "effect": "Sets self-consistency sample count during adaptive verification.",
        },
        "static_rules": {"consumed": False, "component": "none", "effect": "Ignored."},
        "fixed_small": {"consumed": False, "component": "none", "effect": "Ignored."},
        "fixed_medium": {"consumed": False, "component": "none", "effect": "Ignored."},
        "fixed_large": {"consumed": False, "component": "none", "effect": "Ignored."},
        "fixed_max": {"consumed": False, "component": "none", "effect": "Ignored."},
    },
    "max_cost_units": {
        "adaptive": {
            "consumed": True,
            "component": "router.planner & executor.budget",
            "effect": "Caps total relative cost units during execution/escalation.",
        },
        "static_rules": {
            "consumed": True,
            "component": "executor.budget",
            "effect": "Caps execution budget when enforced.",
        },
        "fixed_small": {"consumed": True, "component": "executor.budget", "effect": "Budget cap."},
        "fixed_medium": {"consumed": True, "component": "executor.budget", "effect": "Budget cap."},
        "fixed_large": {"consumed": True, "component": "executor.budget", "effect": "Budget cap."},
        "fixed_max": {"consumed": True, "component": "executor.budget", "effect": "Budget cap."},
    },
    "max_latency_ms": {
        "adaptive": {
            "consumed": True,
            "component": "router.planner & executor.budget",
            "effect": "Enforces request latency deadline.",
        },
        "static_rules": {
            "consumed": True,
            "component": "executor.budget",
            "effect": "Latency cap.",
        },
        "fixed_small": {"consumed": True, "component": "executor.budget", "effect": "Latency cap."},
        "fixed_medium": {
            "consumed": True,
            "component": "executor.budget",
            "effect": "Latency cap.",
        },
        "fixed_large": {"consumed": True, "component": "executor.budget", "effect": "Latency cap."},
        "fixed_max": {"consumed": True, "component": "executor.budget", "effect": "Latency cap."},
    },
    "max_escalations": {
        "adaptive": {
            "consumed": True,
            "component": "router.planner & executor.budget",
            "effect": "Caps number of adaptive escalations per request.",
        },
        "static_rules": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: static_rules does not escalate.",
        },
        "fixed_small": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: no escalation.",
        },
        "fixed_medium": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: no escalation.",
        },
        "fixed_large": {
            "consumed": False,
            "component": "none",
            "effect": "Ignored: no escalation.",
        },
        "fixed_max": {"consumed": False, "component": "none", "effect": "Ignored: no escalation."},
    },
}


def get_applicability_for_strategy(strategy: PublicMode) -> list[dict[str, Any]]:
    """Return applicability entries for every supported policy parameter under `strategy`."""
    rows: list[dict[str, Any]] = []
    for param, by_strategy in POLICY_APPLICABILITY_MATRIX.items():
        entry = by_strategy[strategy]
        rows.append({"parameter": param, "strategy": strategy, **entry})
    return rows


def check_changed_parameters_applicability(
    strategy: PublicMode,
    changed_param_paths: list[str],
) -> dict[str, list[str]]:
    """Classify changed dotted parameter paths into `applicable` vs `ignored` for `strategy`."""
    applicable: list[str] = []
    ignored: list[str] = []
    for path in changed_param_paths:
        root_key = path.split(".")[0]
        entry = POLICY_APPLICABILITY_MATRIX.get(root_key, {}).get(strategy)
        if entry and entry["consumed"]:
            applicable.append(path)
        else:
            ignored.append(path)
    return {"applicable": applicable, "ignored": ignored}

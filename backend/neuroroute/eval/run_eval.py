"""Evaluation runner and validation-only policy tuner (Section 8, 12AC, AY, Phase 3A)."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import yaml

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.baselines.static_rules import run_static_rules
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig, load_config
from neuroroute.core.schemas import (
    ArtifactPolicy,
    ErrorCode,
    EvalItem,
    MockScenarioContext,
    NeuroRouteError,
    ProviderMode,
    QueryRequest,
    QueryResponse,
    SplitName,
)
from neuroroute.eval.dataset_builder import load_dataset
from neuroroute.eval.graders import grade_item
from neuroroute.providers.base import ProviderCallLedger
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive

MOCK_TUNED_POLICY_REL = Path("config/mock/policy.tuned.mock.yaml")
LIVE_TUNED_POLICY_REL = Path("config/policy.tuned.yaml")

CORE_MODES = [
    "fixed_small",
    "fixed_medium",
    "fixed_large",
    "fixed_max",
    "static_rules",
    "adaptive_cold",
    "adaptive_tuned",
    "no_escalation",
]


def estimate_eval_calls(items: list[EvalItem], modes: list[str]) -> dict[str, Any]:
    """Dry-run call estimator across all selected modes."""
    per_mode: dict[str, int] = {}
    for m in modes:
        mult = 1.0
        if m == "fixed_max":
            mult = 2.0
        elif m in ("adaptive_cold", "adaptive_tuned", "no_escalation"):
            mult = 2.2
        elif m == "static_rules":
            mult = 1.5
        gen = int(round(len(items) * mult))
        rubric = sum(1 for it in items if it.grader == "llm_rubric")
        per_mode[m] = gen + rubric
    return {
        "dry_run": True,
        "items": len(items),
        "modes": modes,
        "per_mode_estimated_calls": per_mode,
        "total_estimated_calls": sum(per_mode.values()),
    }


def _load_image_b64(project_root: Path, rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    p = project_root / rel_path
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _build_request(item: EvalItem, mode: str, project_root: Path) -> QueryRequest:
    req_mode = "adaptive" if mode in ("adaptive_cold", "adaptive_tuned", "no_escalation") else mode
    return QueryRequest(
        query=item.query,
        mode=req_mode,  # type: ignore[arg-type]
        image_b64=_load_image_b64(project_root, item.image_path),
    )


def _apply_mock_tuned_policy(config: AppConfig) -> AppConfig:
    """Explicit internal-only loader for config/mock/policy.tuned.mock.yaml (MOCK only)."""
    mock_path = config.project_root / MOCK_TUNED_POLICY_REL
    if not mock_path.exists():
        raise FileNotFoundError(f"Mock tuned policy not found: {mock_path}")
    overrides = yaml.safe_load(mock_path.read_text(encoding="utf-8")) or {}
    merged = config.policy.model_dump()
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    cfg_copy = config.model_copy(deep=True)
    cfg_copy.policy = cfg_copy.policy.model_validate(merged)
    return cfg_copy


async def tune_policy_on_validation(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    val_items: list[EvalItem],
    *,
    provider_mode: ProviderMode = "mock",
    min_feasible_acc: float = 0.0,
) -> dict[str, Any]:
    """Grid-search tau_route, tau_accept, epsilon on VALIDATION only.

    Writes config/mock/policy.tuned.mock.yaml in MOCK mode (NEVER config/policy.tuned.yaml).
    Writes config/policy.tuned.yaml ONLY in LIVE mode.
    """
    if any(it.split == "test" for it in val_items):
        raise ValueError("Split-leakage violation: test split forbidden during policy tuning.")

    candidates = [
        {
            "tau_route": {"low": 0.60, "medium": 0.72, "high": 0.85},
            "tau_accept": {"low": 0.65, "medium": 0.74, "high": 0.88},
            "epsilon": 0.02,
        },
        {
            "tau_route": {"low": 0.70, "medium": 0.80, "high": 0.90},
            "tau_accept": {"low": 0.70, "medium": 0.78, "high": 0.88},
            "epsilon": 0.03,
        },
        {
            "tau_route": {"low": 0.85, "medium": 0.85, "high": 0.92},
            "tau_accept": {"low": 0.72, "medium": 0.80, "high": 0.90},
            "epsilon": 0.03,
        },
        {
            "tau_route": {"low": 0.90, "medium": 0.90, "high": 0.94},
            "tau_accept": {"low": 0.75, "medium": 0.82, "high": 0.90},
            "epsilon": 0.04,
        },
        {
            "tau_route": {"low": 0.95, "medium": 0.95, "high": 0.96},
            "tau_accept": {"low": 0.78, "medium": 0.85, "high": 0.92},
            "epsilon": 0.05,
        },
    ]
    # Guard: never allow tau_accept[high] to be lowered below default 0.88
    default_high_accept = float(config.policy.tau_accept.get("high", 0.88))
    for c in candidates:
        assert float(c["tau_accept"]["high"]) >= default_high_accept  # type: ignore[index]

    best_score = -1e9
    best_cand = candidates[1]
    cand_results: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        c_cfg = config.model_copy(deep=True)
        c_cfg.policy.tau_route = dict(cand["tau_route"])  # type: ignore[arg-type]
        c_cfg.policy.tau_accept = dict(cand["tau_accept"])  # type: ignore[arg-type]
        c_cfg.policy.epsilon = float(cand["epsilon"])  # type: ignore[arg-type]

        beh_ok = 0
        total_cu = 0.0
        start_tiers: dict[str, int] = {"S": 0, "M": 0, "L": 0}
        esc_cnt = 0
        abs_cnt = 0
        for it in val_items:
            req = _build_request(it, "adaptive", config.project_root)
            scen = (
                MockScenarioContext(
                    seed=42,
                    gold_answer=str(it.gold),
                    difficulty=0.2 if it.category in ("A", "B") else 0.55,
                )
                if provider_mode == "mock"
                else None
            )
            resp = await run_adaptive(
                req,
                c_cfg,
                registry,
                retriever,
                internal_mode="adaptive",
                artifact_policy=ArtifactPolicy.NEVER,
                strict_live=(provider_mode == "live"),
                allow_mock_fallback=(provider_mode == "mock"),
                scenario_context=scen,
                cache_namespace=f"tune_{provider_mode}_c{idx}",
            )
            gen_first = next((n for n in resp.plan.nodes if n.type == "generate"), None)
            st = str(gen_first.params.get("tier", "S")) if gen_first else "S"
            if st in start_tiers:
                start_tiers[st] += 1
            if resp.escalations:
                esc_cnt += 1
            if resp.abstained:
                abs_cnt += 1
            g = await grade_item(
                item=it,
                answer=resp.answer,
                abstained=resp.abstained,
                config=c_cfg,
                registry=registry,
                provider_mode=provider_mode,
                scenario_context=scen,
            )
            if g.outcome in ("correct_answer", "appropriate_abstention"):
                beh_ok += 1
            total_cu += resp.totals.relative_cost_units

        acc = beh_ok / len(val_items) if val_items else 0.0
        mean_cu = total_cu / len(val_items) if val_items else 0.0
        utility = acc - 0.05 * mean_cu
        is_feasible = acc >= min_feasible_acc
        cand_results.append(
            {
                "candidate_idx": idx,
                "params": cand,
                "start_tier_counts": start_tiers,
                "escalation_count": esc_cnt,
                "abstention_count": abs_cnt,
                "accuracy": round(acc, 4),
                "mean_cu": round(mean_cu, 4),
                "utility": round(utility, 4),
                "feasible": is_feasible,
            }
        )
        if is_feasible and utility > best_score:
            best_score = utility
            best_cand = cand

    feasible_cands = [c for c in cand_results if c["feasible"]]
    best_acc = max((c["accuracy"] for c in cand_results), default=0.0)
    out_rel = MOCK_TUNED_POLICY_REL if provider_mode == "mock" else LIVE_TUNED_POLICY_REL
    out_path = config.project_root / out_rel

    if not feasible_cands:
        # Remove stale tuned file if present; never write or load an infeasible policy
        if out_path.exists():
            out_path.unlink()
        return {
            "provider_mode": provider_mode,
            "feasible": False,
            "status": "no_feasible_policy",
            "min_feasible_acc": round(min_feasible_acc, 4),
            "best_accuracy": round(best_acc, 4),
            "written_path": None,
            "selected": None,
            "candidates": cand_results,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# MOCK-TUNED POLICY (software plumbing only; NEVER loaded by public adaptive or LIVE)\n"
        if provider_mode == "mock"
        else "# LIVE VALIDATION-TUNED POLICY (AY)\n"
    )
    out_path.write_text(header + yaml.safe_dump(best_cand, sort_keys=False), encoding="utf-8")
    return {
        "provider_mode": provider_mode,
        "feasible": True,
        "status": "feasible_policy_selected",
        "min_feasible_acc": round(min_feasible_acc, 4),
        "best_accuracy": round(best_acc, 4),
        "written_path": str(out_rel),
        "selected": best_cand,
        "candidates": cand_results,
    }


async def run_mode_evaluation(
    mode: str,
    items: list[EvalItem],
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    provider_mode: ProviderMode = "mock",
    split: SplitName = "val",
    max_live_calls: int | None = None,
) -> dict[str, Any]:
    """Evaluate one mode on the given split and persist results/runs_<mode>.<provider>.jsonl."""
    # Guard: adaptive_tuned in LIVE mode requires trusted config/policy.tuned.yaml
    if mode == "adaptive_tuned" and provider_mode == "live":
        if not (config.project_root / LIVE_TUNED_POLICY_REL).exists():
            return {
                "mode": mode,
                "status": "SKIPPED",
                "reason": "no trusted tuned policy",
                "rows": [],
            }

    results_dir = config.project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"runs_{mode}.{provider_mode}.jsonl"

    rows: list[dict[str, Any]] = []
    calls_used = 0
    incomplete = 0

    for it in items:
        if max_live_calls is not None and calls_used >= max_live_calls:
            incomplete += 1
            rows.append(
                {
                    "id": it.id,
                    "group_id": it.group_id,
                    "category": it.category,
                    "split": split,
                    "mode": mode,
                    "provider_mode": provider_mode,
                    "completed": False,
                    "incomplete_reason": "max_live_calls_reached",
                }
            )
            continue

        req = _build_request(it, mode, config.project_root)
        scen = (
            MockScenarioContext(
                seed=42,
                gold_answer=str(it.gold),
                difficulty=0.2 if it.category in ("A", "B") else 0.55,
            )
            if provider_mode == "mock"
            else None
        )
        t0 = time.perf_counter()
        resp: QueryResponse
        ns = f"eval_{split}_{provider_mode}_{mode}"

        strict_live = provider_mode == "live"
        allow_mock_fallback = provider_mode == "mock"

        try:
            if mode in ("fixed_small", "fixed_medium", "fixed_large", "fixed_max"):
                resp = await run_fixed_pipeline(
                    req,
                    config,
                    registry,
                    retriever,
                    cache_namespace=ns,
                    strict_live=strict_live,
                    allow_mock_fallback=allow_mock_fallback,
                    scenario_context=scen,
                )
            elif mode == "static_rules":
                resp = await run_static_rules(
                    req,
                    config,
                    registry,
                    retriever,
                    cache_namespace=ns,
                    strict_live=strict_live,
                    allow_mock_fallback=allow_mock_fallback,
                    scenario_context=scen,
                )
            elif mode == "adaptive_cold":
                cold_cfg = load_config(
                    project_root=config.project_root, artifact_policy=ArtifactPolicy.NEVER
                )
                resp = await run_adaptive(
                    req,
                    cold_cfg,
                    registry,
                    retriever,
                    internal_mode="adaptive_cold",
                    cache_namespace=ns,
                    strict_live=strict_live,
                    allow_mock_fallback=allow_mock_fallback,
                    scenario_context=scen,
                )
            elif mode == "adaptive_tuned":
                if provider_mode == "mock":
                    tuned_cfg = _apply_mock_tuned_policy(config)
                    resp = await run_adaptive(
                        req,
                        tuned_cfg,
                        registry,
                        retriever,
                        internal_mode="adaptive",
                        cache_namespace=ns,
                        strict_live=strict_live,
                        allow_mock_fallback=allow_mock_fallback,
                        scenario_context=scen,
                    )
                else:
                    resp = await run_adaptive(
                        req,
                        config,
                        registry,
                        retriever,
                        internal_mode="adaptive_tuned",
                        cache_namespace=ns,
                        strict_live=strict_live,
                        allow_mock_fallback=allow_mock_fallback,
                        scenario_context=scen,
                    )
            elif mode == "no_escalation":
                resp = await run_adaptive(
                    req,
                    config,
                    registry,
                    retriever,
                    internal_mode="adaptive_cold",
                    disable_escalation=True,
                    cache_namespace=ns,
                    strict_live=strict_live,
                    allow_mock_fallback=allow_mock_fallback,
                    scenario_context=scen,
                )
            else:
                raise ValueError(f"Unsupported evaluation mode: {mode}")

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            calls_used += max(1, resp.totals.n_model_calls)

            grade = await grade_item(
                item=it,
                answer=resp.answer,
                abstained=resp.abstained,
                config=config,
                registry=registry,
                provider_mode=provider_mode,
                scenario_context=scen,
            )
            if it.grader == "llm_rubric":
                calls_used += 1
        except NeuroRouteError as exc:
            if exc.code == ErrorCode.BUDGET_EXHAUSTED:
                incomplete += 1
                rows.append(
                    {
                        "id": it.id,
                        "group_id": it.group_id,
                        "category": it.category,
                        "split": split,
                        "mode": mode,
                        "provider_mode": provider_mode,
                        "completed": False,
                        "incomplete_reason": "max_live_calls_reached",
                    }
                )
                continue
            raise

        # Determine final generator tier used
        gen_nodes = [n for n in resp.trace if n.type == "generate"]
        final_tier = (
            gen_nodes[-1].component.split(":", 1)[-1]
            if gen_nodes and ":" in gen_nodes[-1].component
            else "S"
        )
        ver_nodes = [n for n in resp.trace if n.type == "verify"]
        ver_flagged = any(
            (n.output or {}).get("verdict") in ("unsupported", "uncertain") for n in ver_nodes
        )

        row = {
            "id": it.id,
            "group_id": it.group_id,
            "category": it.category,
            "risk": it.risk,
            "split": split,
            "mode": mode,
            "provider_mode": provider_mode,
            "completed": True,
            "should_abstain": it.should_abstain,
            "abstained": resp.abstained,
            "abstention_reason": resp.abstention_reason,
            "low_confidence": resp.low_confidence,
            "outcome": grade.outcome,
            "correct": grade.correct,
            "provenance": grade.provenance,
            "confidence": resp.confidence_report.estimated_correctness_score,
            "verification_status": resp.verification_status,
            "evidence_class": resp.evidence_class,
            "verifier_ran": bool(ver_nodes),
            "verifier_flagged": ver_flagged,
            "escalated": len(resp.escalations) > 0,
            "n_escalations": len(resp.escalations),
            "final_tier": final_tier,
            "cost_units": resp.totals.relative_cost_units,
            "cache_neutral_latency_ms": resp.totals.accumulated_attempt_latency_ms,
            "wall_clock_latency_ms": wall_ms,
            "n_model_calls": resp.totals.n_model_calls,
            "trace_len": len(resp.trace),
        }
        rows.append(row)

    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {
        "mode": mode,
        "status": "COMPLETED" if incomplete == 0 else "PARTIAL",
        "path": str(out_path),
        "completed": sum(1 for r in rows if r.get("completed")),
        "incomplete": incomplete,
        "calls_used": calls_used,
        "rows": rows,
    }


async def run_full_validation_eval(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    provider_mode: ProviderMode = "mock",
    dry_run: bool = False,
    max_live_calls: int | None = None,
    modes: list[str] | None = None,
) -> dict[str, Any]:
    """Run the 12AC validation evaluation sequence (never touches test split)."""
    val_items = load_dataset(config.project_root, split="val")
    selected_modes = modes or list(CORE_MODES)

    if dry_run:
        return estimate_eval_calls(val_items, selected_modes)

    if max_live_calls is not None and registry.ledger.max_calls is None:
        registry.ledger = ProviderCallLedger(max_calls=max_live_calls)

    # Evaluate fixed baselines first so tuning can check feasibility vs best_fixed - 0.01
    fixed_modes = [m for m in selected_modes if m.startswith("fixed_")]
    other_modes = [m for m in selected_modes if not m.startswith("fixed_")]

    mode_results: dict[str, Any] = {}
    for m in fixed_modes:
        mode_results[m] = await run_mode_evaluation(
            m,
            val_items,
            config,
            registry,
            retriever,
            provider_mode=provider_mode,
            split="val",
            max_live_calls=max_live_calls,
        )

    best_fixed_acc = 0.0
    for m in fixed_modes:
        rws = [r for r in mode_results[m].get("rows", []) if r.get("completed")]
        if rws:
            acc = sum(
                1 for r in rws if r.get("outcome") in ("correct_answer", "appropriate_abstention")
            ) / len(rws)
            best_fixed_acc = max(best_fixed_acc, acc)

    # Tune policy on validation with feasibility check (acc >= best_fixed_acc - 0.01)
    tuning_info = await tune_policy_on_validation(
        config,
        registry,
        retriever,
        val_items,
        provider_mode=provider_mode,
        min_feasible_acc=best_fixed_acc - 0.01,
    )

    for m in other_modes:
        if m == "adaptive_tuned" and not tuning_info.get("feasible", False):
            mode_results[m] = {
                "mode": m,
                "status": "SKIPPED",
                "reason": (
                    f"no feasible policy on validation "
                    f"(best candidate acc={tuning_info.get('best_accuracy')} < "
                    f"min_feasible_acc={tuning_info.get('min_feasible_acc')})"
                ),
                "rows": [],
            }
            # Remove stale mock runs file if present so report reflects SKIPPED cleanly
            stale_runs = config.project_root / "results" / f"runs_{m}.{provider_mode}.jsonl"
            if stale_runs.exists():
                stale_runs.unlink()
            continue
        mode_results[m] = await run_mode_evaluation(
            m,
            val_items,
            config,
            registry,
            retriever,
            provider_mode=provider_mode,
            split="val",
            max_live_calls=max_live_calls,
        )

    # Record adaptive_trained as SKIPPED (SHOULD learner deferred, no trusted artifact)
    mode_results["adaptive_trained"] = {
        "mode": "adaptive_trained",
        "status": "SKIPPED",
        "reason": "no trusted trained artifact (optional SHOULD learner deferred)",
        "rows": [],
    }

    return {
        "split": "val",
        "provider_mode": provider_mode,
        "tuning": tuning_info,
        "modes": {
            k: {mk: mv for mk, mv in v.items() if mk != "rows"} for k, v in mode_results.items()
        },
        "mode_rows": {k: v.get("rows", []) for k, v in mode_results.items()},
    }

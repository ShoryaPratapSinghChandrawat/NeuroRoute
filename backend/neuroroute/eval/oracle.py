"""Oracle runs for train+validation items (Section 8, 12AC, 12AL, Phase 3A)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from neuroroute.components.generate import run_generate
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.cost import CostMeter
from neuroroute.core.schemas import (
    EvalItem,
    MockScenarioContext,
    OracleRecord,
    ProviderMode,
    compute_oracle_record_id,
)
from neuroroute.eval.dataset_builder import load_dataset
from neuroroute.eval.graders import grade_item, write_spot_check_csv
from neuroroute.providers.registry import ProviderRegistry


def _eval_config_id(config: AppConfig) -> str:
    payload = {
        "tiers": {k: v.model_dump() for k, v in config.models.tiers.items()},
        "tau_kb": config.retrieval.tau_kb,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = OracleRecord.model_validate_json(line)
            if rec.record_id:
                ids.add(rec.record_id)
        except Exception:
            continue
    return ids


def estimate_oracle_calls(items: list[EvalItem]) -> dict[str, int]:
    """Dry-run call estimator for oracle runs."""
    gen_calls = 0
    grade_calls = 0
    for it in items:
        variants = ["S", "M", "L"] + (["L_retrieval"] if it.category == "C" else [])
        gen_calls += len(variants)
        if it.grader == "llm_rubric":
            grade_calls += len(variants)
    return {
        "items": len(items),
        "generation_calls": gen_calls,
        "grader_calls": grade_calls,
        "total_estimated_calls": gen_calls + grade_calls,
    }


async def run_oracle(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    *,
    provider_mode: ProviderMode = "mock",
    dry_run: bool = False,
    max_live_calls: int | None = None,
    limit_items: int | None = None,
    out_path_override: Path | None = None,
) -> dict[str, Any]:
    """Run S, M, L (+ L_retrieval for C) on train+val items; resumable & ledger-bounded."""
    all_items = load_dataset(config.project_root)
    # Never include test split in oracle runs (honesty guardrail)
    items = [it for it in all_items if it.split in ("train", "val")]
    if limit_items is not None:
        items = items[:limit_items]

    meta_path = config.project_root / "backend" / "data" / "eval" / "dataset_meta.json"
    dataset_version = (
        json.loads(meta_path.read_text(encoding="utf-8"))["dataset_version"]
        if meta_path.exists()
        else "unknown"
    )
    est = estimate_oracle_calls(items)
    if dry_run:
        return {"dry_run": True, "provider_mode": provider_mode, **est}

    cfg_id = _eval_config_id(config)
    out_path = out_path_override or (
        config.project_root / "backend" / "data" / "eval" / (f"oracle_runs.{provider_mode}.jsonl")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Retain only records matching current dataset_version and evaluation_config_id
    if out_path.exists():
        kept = []
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = OracleRecord.model_validate_json(ln)
                if r.dataset_version == dataset_version and r.evaluation_config_id == cfg_id:
                    kept.append(ln)
            except Exception:
                continue
        out_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    existing_ids = _load_existing_ids(out_path)
    meter = CostMeter(config)

    completed = 0
    skipped = 0
    incomplete = 0
    calls_used = 0
    spot_rows: list[dict[str, Any]] = []

    with out_path.open("a", encoding="utf-8") as fh:
        for it in items:
            variants = ["S", "M", "L"] + (["L_retrieval"] if it.category == "C" else [])
            for variant in variants:
                rec_id = compute_oracle_record_id(
                    it.id, variant, cfg_id, provider_mode, dataset_version
                )
                if rec_id in existing_ids:
                    skipped += 1
                    continue

                needed = 1 + (1 if it.grader == "llm_rubric" else 0)
                if max_live_calls is not None and (calls_used + needed) > max_live_calls:
                    incomplete += 1
                    continue

                tier = "L" if variant == "L_retrieval" else variant
                use_ret = variant == "L_retrieval"
                chunks = (
                    retriever.retrieve(it.query, filter_below_threshold=True) if use_ret else []
                )

                # Load image caption context for category F in mock mode
                vision_text: str | None = None
                if it.image_path:
                    cap_p = (config.project_root / it.image_path).with_suffix(".caption.txt")
                    if cap_p.exists() and provider_mode == "mock":
                        vision_text = cap_p.read_text(encoding="utf-8").strip()
                    elif (config.project_root / it.image_path).exists():
                        _ = base64.b64encode(
                            (config.project_root / it.image_path).read_bytes()
                        ).decode("ascii")

                scen = (
                    MockScenarioContext(
                        seed=42,
                        gold_answer=str(it.gold),
                        difficulty=0.2 if it.category in ("A", "B") else 0.55,
                    )
                    if provider_mode == "mock"
                    else None
                )
                chunk_dicts = [
                    {"doc": c.doc, "chunk_id": c.chunk_id, "text": c.text} for c in chunks
                ]
                if vision_text:
                    chunk_dicts.append(
                        {"doc": "vision_caption", "chunk_id": it.id, "text": vision_text}
                    )
                node_res = await run_generate(
                    node_id=f"ora_{variant}",
                    registry=registry,
                    cost_meter=meter,
                    tier=tier,
                    query=it.query,
                    context_chunks=chunk_dicts or None,
                    cache_namespace=f"oracle_{provider_mode}_{variant}",
                    strict_live=(provider_mode == "live"),
                    allow_mock_fallback=(provider_mode == "mock"),
                    scenario_context=scen,
                )
                calls_used += 1
                answer = str(
                    (node_res.output or {}).get("answer", "") or node_res.output_preview or ""
                )
                grade = await grade_item(
                    item=it,
                    answer=answer,
                    abstained=False,
                    config=config,
                    registry=registry,
                    provider_mode=provider_mode,
                    scenario_context=scen,
                )
                if it.grader == "llm_rubric":
                    calls_used += 1

                rec = OracleRecord(
                    record_id=rec_id,
                    case_id=it.id,
                    group_id=it.group_id,
                    split=it.split,
                    query=it.query,
                    tier=tier,  # type: ignore[arg-type]
                    route_variant=variant,
                    components_used=(
                        ["retrieve", f"generate:{tier}"] if use_ret else [f"generate:{tier}"]
                    ),
                    retrieval_used=use_ret,
                    verification_used=False,
                    evaluation_config_id=cfg_id,
                    correct=grade.correct,
                    outcome=grade.outcome,
                    cost_units=node_res.cost_units,
                    latency_ms=node_res.original_inference_latency_ms,
                    original_inference_latency_ms=node_res.original_inference_latency_ms,
                    tokens_in=node_res.tokens_in,
                    tokens_out=node_res.tokens_out,
                    provenance=grade.provenance,
                    provider_mode=provider_mode,
                    model_id=config.models.tiers[tier].model_id,
                    dataset_version=dataset_version,
                )
                fh.write(rec.model_dump_json() + "\n")
                existing_ids.add(rec_id)
                completed += 1
                spot_rows.append(
                    {
                        "record_id": rec_id,
                        "case_id": it.id,
                        "route_variant": variant,
                        "query": it.query,
                        "model_answer": answer[:240],
                        "gold": str(it.gold),
                        "outcome": grade.outcome,
                    }
                )

    spot_path = config.project_root / "backend" / "data" / "eval" / "spot_check.csv"
    if spot_rows:
        write_spot_check_csv(spot_rows, spot_path, sample_size=20)

    return {
        "dry_run": False,
        "provider_mode": provider_mode,
        "oracle_path": str(out_path),
        "completed": completed,
        "skipped_resumed": skipped,
        "incomplete_due_to_cap": incomplete,
        "calls_used": calls_used,
        "spot_check_csv": str(spot_path),
    }

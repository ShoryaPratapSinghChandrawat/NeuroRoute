"""Train-only BM25 k refit and validation-only tau_kb calibration (12T, Phase 3A)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import yaml

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import EvalItem


def _assert_no_test_items(items: list[EvalItem], stage: str) -> None:
    if any(it.split == "test" for it in items):
        raise ValueError(f"Split-leakage violation: test items forbidden during {stage}.")


def calibrate_retrieval(
    config: AppConfig,
    train_items: list[EvalItem],
    val_items: list[EvalItem],
    *,
    write_config: bool = True,
) -> dict[str, Any]:
    """Fit bm25_norm_k on train only; calibrate tau_kb on val only; write config/retrieval.yaml."""
    _assert_no_test_items(train_items, "BM25 k fitting (train)")
    _assert_no_test_items(val_items, "tau_kb calibration (val)")

    ret = HybridRetriever(
        config.project_root / "backend" / "data" / "kb_docs",
        config.project_root / "backend" / "data" / "index",
        config.retrieval,
    )
    ret.load_or_build()

    # 1. Fit BM25 normalization k on TRAIN split only (median positive raw BM25 score)
    pos_train = [it for it in train_items if it.category == "C"]
    neg_train = [it for it in train_items if it.category in ("A", "B", "D", "E")]

    pos_bm25: list[float] = []
    for it in pos_train:
        cands = ret.score_candidates(it.query)
        if cands:
            pos_bm25.append(max(c.bm25_raw for c in cands))
    fitted_k = round(float(np.median(pos_bm25)) if pos_bm25 else 5.0, 4)
    fitted_k = max(1.0, fitted_k)

    # Apply fitted_k temporarily to retriever config before val calibration
    ret.config.bm25_norm_k = fitted_k

    # 2. Calibrate tau_kb on VALIDATION split only
    pos_val = [it for it in val_items if it.category == "C"]
    neg_val = [it for it in val_items if it.category in ("A", "B", "D", "E")]

    pos_scores = [ret.kb_affinity(it.query) for it in pos_val]
    neg_scores = [ret.kb_affinity(it.query) for it in neg_val]

    max_neg = max(neg_scores) if neg_scores else 0.0
    # Place tau_kb just above max_neg so negatives inject nothing, maximizing positive recall
    best_tau = round(min(0.95, max_neg + 0.015), 4)
    val_neg_fp = sum(1 for s in neg_scores if s >= best_tau)
    val_pos_tp = sum(1 for s in pos_scores if s >= best_tau)

    result = {
        "bm25_norm_k": fitted_k,
        "tau_kb": best_tau,
        "tau_kb_provisional": False,
        "train_pos_n": len(pos_train),
        "train_neg_n": len(neg_train),
        "val_pos_n": len(pos_val),
        "val_neg_n": len(neg_val),
        "val_pos_recall": round(val_pos_tp / len(pos_val), 4) if pos_val else 0.0,
        "val_neg_false_positives": val_neg_fp,
        "val_max_neg_score": round(max_neg, 4),
    }

    if write_config:
        cfg_path = config.project_root / "config" / "retrieval.yaml"
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        raw_cfg["bm25_norm_k"] = fitted_k
        raw_cfg["bm25_norm_k_provisional"] = False
        raw_cfg["tau_kb"] = best_tau
        raw_cfg["tau_kb_provisional"] = False
        cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

        meta_path = config.project_root / "backend" / "data" / "index" / "index_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {}
        meta["bm25_norm_k"] = fitted_k
        meta["tau_kb"] = best_tau
        meta["tau_kb_provisional"] = False
        meta["calibration_summary"] = result
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return result

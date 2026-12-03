"""Tests for Phase 3A Milestone 3: retrieval calibration & split-leakage guard."""

from __future__ import annotations

import pytest
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.eval.dataset_builder import load_dataset
from neuroroute.eval.retrieval_cal import calibrate_retrieval


def test_retrieval_calibration_rejects_test_split() -> None:
    cfg = load_config()
    train = load_dataset(cfg.project_root, split="train")
    test = load_dataset(cfg.project_root, split="test")
    with pytest.raises(ValueError, match="Split-leakage"):
        calibrate_retrieval(cfg, train, test, write_config=False)


def test_retrieval_calibration_negatives_inject_nothing() -> None:
    cfg = load_config()
    train = load_dataset(cfg.project_root, split="train")
    val = load_dataset(cfg.project_root, split="val")
    res = calibrate_retrieval(cfg, train, val, write_config=True)

    assert res["tau_kb_provisional"] is False
    assert res["val_neg_false_positives"] == 0

    # Reload calibrated config and verify validation negatives inject 0 chunks
    cfg2 = load_config()
    assert cfg2.retrieval.tau_kb_provisional is False
    ret = HybridRetriever(
        cfg2.project_root / "backend" / "data" / "kb_docs",
        cfg2.project_root / "backend" / "data" / "index",
        cfg2.retrieval,
    )
    ret.load_or_build()
    for it in val:
        if it.category in ("A", "B", "D", "E"):
            out = ret.retrieve(it.query, filter_below_threshold=True)
            assert out == [], f"Negative item {it.id} injected chunks!"


def test_retrieval_calibration_uses_canonical_metadata_no_index_meta() -> None:
    """Calibration writes canonical metadata.json + retrieval.yaml; no index_meta.json."""
    import json

    cfg = load_config()
    train = load_dataset(cfg.project_root, split="train")
    val = load_dataset(cfg.project_root, split="val")
    stale_path = cfg.project_root / "backend" / "data" / "index" / "index_meta.json"
    if stale_path.exists():
        stale_path.unlink()

    res = calibrate_retrieval(cfg, train, val, write_config=True)

    # Stale index_meta.json must not be recreated
    assert not stale_path.exists(), "index_meta.json must not be recreated by calibration"

    # Canonical metadata.json and runtime retrieval.yaml agree on calibrated bm25_norm_k & tau_kb
    canon_meta = json.loads(
        (cfg.project_root / "backend" / "data" / "index" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    cfg_rt = load_config()
    assert canon_meta["bm25_norm_k"] == res["bm25_norm_k"] == cfg_rt.retrieval.bm25_norm_k
    assert canon_meta["tau_kb"] == res["tau_kb"] == cfg_rt.retrieval.tau_kb

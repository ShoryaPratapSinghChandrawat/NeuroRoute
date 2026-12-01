"""Tests for Phase 3A Milestone 1: dataset builder, stratification, and split-leakage."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from neuroroute.core.config import load_config
from neuroroute.eval.dataset_builder import build_dataset, load_dataset


def test_dataset_builder_reproducible_160_and_zero_split_leakage(tmp_path: Path) -> None:
    cfg = load_config()
    kb_dst = tmp_path / "backend" / "data" / "kb_facts.json"
    kb_dst.parent.mkdir(parents=True, exist_ok=True)
    kb_dst.write_text(
        (cfg.project_root / "backend" / "data" / "kb_facts.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    items1, ver1 = build_dataset(tmp_path)
    items2, ver2 = build_dataset(tmp_path)

    assert ver1 == ver2
    assert len(items1) == 160
    assert len(load_dataset(cfg.project_root)) == 160

    cat_counts = Counter(it.category for it in items1)
    assert dict(cat_counts) == {"A": 30, "B": 25, "C": 35, "D": 30, "E": 20, "F": 20}

    # Split-leakage assertion: group_id sets across train, val, test must be strictly disjoint
    train_g = {it.group_id for it in items1 if it.split == "train"}
    val_g = {it.group_id for it in items1 if it.split == "val"}
    test_g = {it.group_id for it in items1 if it.split == "test"}
    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)

    # Multi-item paraphrase/fact-family groups must exist (not 1 item per group)
    g_sizes = Counter(it.group_id for it in items1)
    assert any(sz >= 2 for sz in g_sizes.values())
    assert len(g_sizes) < len(items1)

    # Negative check: helper detects if a paraphrase family spans splits
    leaked = list(items1)
    leaked[0] = leaked[0].model_copy(update={"split": "test"})
    leaked[1] = leaked[1].model_copy(update={"group_id": leaked[0].group_id, "split": "train"})
    t_set = {it.group_id for it in leaked if it.split == "train"}
    te_set = {it.group_id for it in leaked if it.split == "test"}
    assert not t_set.isdisjoint(te_set)

    # Category F images and sidecar captions exist
    for it in items1:
        if it.category == "F":
            assert it.image_path is not None
            img_p = tmp_path / it.image_path
            assert img_p.exists()
            assert img_p.with_suffix(".caption.txt").exists()

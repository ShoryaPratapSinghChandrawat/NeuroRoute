"""Preflight checks and final-test lock lifecycle (12Z, 12AC, Phase 3A)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import ProviderMode
from neuroroute.eval.dataset_builder import load_dataset
from neuroroute.eval.freeze import check_clean_performance_tree
from neuroroute.eval.run_eval import CORE_MODES, estimate_eval_calls


def lock_path_for(project_root: Path, provider_mode: ProviderMode) -> Path:
    """Separate lock files for MOCK plumbing vs LIVE final test (12Z)."""
    fname = "test_run_lock.mock.json" if provider_mode == "mock" else "test_run_lock.json"
    return project_root / "results" / fname


def manifest_path_for(project_root: Path, provider_mode: ProviderMode) -> Path:
    fname = "freeze_manifest.mock.json" if provider_mode == "mock" else "freeze_manifest.json"
    return project_root / "results" / fname


def run_preflight(
    config: AppConfig,
    *,
    provider_mode: ProviderMode = "mock",
    max_live_calls: int | None = None,
    require_complete: bool = False,
    resume_run_id: str | None = None,
    check_clean_tree: bool = True,
) -> dict[str, Any]:
    """Run 12Z preflight checks. NEVER creates a lock on failure."""
    errors: list[str] = []
    warnings: list[str] = []

    m_path = manifest_path_for(config.project_root, provider_mode)
    if not m_path.exists():
        errors.append(f"Freeze manifest missing: {m_path.name}")

    if check_clean_tree:
        dirty = check_clean_performance_tree(config.project_root)
        if dirty:
            errors.append(f"Dirty performance-affecting files: {', '.join(dirty)}")

    # Check lock state
    l_path = lock_path_for(config.project_root, provider_mode)
    if l_path.exists():
        lock = json.loads(l_path.read_text(encoding="utf-8"))
        status = lock.get("status")
        if status == "completed" and provider_mode == "live":
            errors.append(
                f"Completed LIVE final lock exists (run_id={lock.get('run_id')}); cannot re-run."
            )
        elif status == "in_progress":
            if resume_run_id is None:
                errors.append(
                    f"In-progress lock exists (run_id={lock.get('run_id')}); pass --resume-final."
                )
            elif resume_run_id != lock.get("run_id"):
                errors.append(
                    f"Resume run_id mismatch: lock has {lock.get('run_id')}, got {resume_run_id}."
                )

    from neuroroute.eval.dataset_builder import compute_test_group_hash

    all_items = load_dataset(config.project_root)
    recomputed_tgh = compute_test_group_hash(all_items)
    meta_path = config.project_root / "backend" / "data" / "eval" / "dataset_meta.json"
    if meta_path.exists():
        meta_tgh = json.loads(meta_path.read_text(encoding="utf-8")).get("test_group_hash")
        if meta_tgh != recomputed_tgh:
            errors.append(
                f"test_group_hash mismatch vs dataset_meta.json: "
                f"meta={meta_tgh}, recomputed={recomputed_tgh}."
            )
    manifest_path = (
        config.project_root
        / "results"
        / ("freeze_manifest.mock.json" if provider_mode == "mock" else "freeze_manifest.json")
    )
    if manifest_path.exists():
        man_tgh = json.loads(manifest_path.read_text(encoding="utf-8")).get("test_group_hash")
        if man_tgh != recomputed_tgh:
            errors.append(
                f"test_group_hash mismatch vs freeze manifest: "
                f"manifest={man_tgh}, recomputed={recomputed_tgh}."
            )

    test_items = [it for it in all_items if it.split == "test"]
    est = estimate_eval_calls(test_items, list(CORE_MODES))
    total_est = int(est["total_estimated_calls"])

    if max_live_calls is not None and max_live_calls < total_est:
        msg = (
            f"Deliberate cap max_live_calls={max_live_calls} < estimated {total_est} "
            "(expected partial completion)."
        )
        if require_complete:
            errors.append(f"--require-complete rejected cap: {msg}")
        else:
            warnings.append(msg)

    return {
        "ok": len(errors) == 0,
        "provider_mode": provider_mode,
        "errors": errors,
        "warnings": warnings,
        "estimated_calls": total_est,
        "lock_path": str(l_path),
    }


def acquire_test_lock(
    project_root: Path,
    *,
    provider_mode: ProviderMode,
    manifest_hash: str,
    resume_run_id: str | None = None,
) -> dict[str, Any]:
    """Create or resume a test-run lock (only called AFTER preflight succeeds)."""
    l_path = lock_path_for(project_root, provider_mode)
    l_path.parent.mkdir(parents=True, exist_ok=True)
    if l_path.exists():
        existing = json.loads(l_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed" and provider_mode == "live":
            raise RuntimeError("Completed LIVE final test lock is immutable and cannot be re-run.")
        if resume_run_id and existing.get("run_id") == resume_run_id:
            return existing
    lock = {
        "run_id": resume_run_id or f"run_{uuid.uuid4().hex[:10]}",
        "provider_mode": provider_mode,
        "manifest_hash": manifest_hash,
        "status": "in_progress",
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
    }
    l_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def complete_test_lock(project_root: Path, *, provider_mode: ProviderMode) -> dict[str, Any]:
    """Mark an existing test-run lock as completed."""
    l_path = lock_path_for(project_root, provider_mode)
    lock = json.loads(l_path.read_text(encoding="utf-8"))
    lock["status"] = "completed"
    lock["completed_at"] = datetime.now(UTC).isoformat()
    l_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock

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
from neuroroute.eval.freeze import (
    _git_head_commit,
    _hash_performance_files,
    check_clean_performance_tree,
)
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
        man_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        man_tgh = man_data.get("test_group_hash")
        if man_tgh != recomputed_tgh:
            errors.append(
                f"test_group_hash mismatch vs freeze manifest: "
                f"manifest={man_tgh}, recomputed={recomputed_tgh}."
            )
        man_commit = man_data.get("git_commit")
        head_commit = _git_head_commit(config.project_root)
        if man_commit and head_commit != "unknown" and man_commit != head_commit:
            errors.append(
                f"Freeze manifest commit mismatch: manifest={man_commit}, HEAD={head_commit}."
            )
        man_hashes = man_data.get("file_hashes")
        if isinstance(man_hashes, dict):
            cur_hashes = _hash_performance_files(config.project_root)
            if cur_hashes != man_hashes:
                changed = sorted(
                    k
                    for k in (set(cur_hashes) | set(man_hashes))
                    if cur_hashes.get(k) != man_hashes.get(k)
                )
                errors.append(
                    f"Freeze manifest file_hashes mismatch for: {', '.join(changed[:10])}"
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


def validate_and_plan_resume_final(
    *,
    lock_path: Path,
    manifest_hash: str,
    resume_run_id: str,
    existing_records_path: Path | None,
    candidate_ids: list[str],
    preflight_ok: bool,
    is_final: bool,
) -> dict[str, Any]:
    """Validate --resume-final <run_id> against lock, manifest hash, preflight, and completed IDs.

    SPEC 12Z:
    - Cannot bypass --final or preflight protections.
    - Supplied run_id must match existing in-progress final lock.
    - Manifest hash must match the locked manifest_hash.
    - Existing completed record IDs are skipped (never duplicated).
    """
    if not is_final:
        raise ValueError("--resume-final requires --final (cannot bypass final-run protections).")
    if not preflight_ok:
        raise ValueError("--resume-final cannot bypass preflight checks.")
    if not lock_path.exists():
        raise ValueError(f"Final lock not found at {lock_path}; cannot resume.")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "in_progress":
        raise ValueError(
            f"Final lock status is '{lock.get('status')}'; only 'in_progress' locks can be resumed."
        )
    if lock.get("run_id") != resume_run_id:
        raise ValueError(
            f"Resume run_id mismatch: lock has '{lock.get('run_id')}', got '{resume_run_id}'."
        )
    if lock.get("manifest_hash") != manifest_hash:
        raise ValueError(
            f"Manifest hash mismatch: lock has '{lock.get('manifest_hash')}', "
            f"current manifest has '{manifest_hash}'."
        )

    completed_ids: set[str] = set()
    if existing_records_path and existing_records_path.exists():
        for line in existing_records_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = rec.get("id") or rec.get("item_id")
            if rid:
                completed_ids.add(str(rid))

    remaining_ids = [cid for cid in candidate_ids if cid not in completed_ids]
    return {
        "run_id": resume_run_id,
        "manifest_hash": manifest_hash,
        "completed_ids": sorted(completed_ids),
        "remaining_ids": remaining_ids,
    }

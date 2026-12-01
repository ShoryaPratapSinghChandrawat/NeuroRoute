"""Full-coverage freeze manifest builder (12AC, 12AQ, AY, Phase 3A)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neuroroute.core.config import AppConfig

OUTPUT_ARTIFACT_PREFIXES = (
    "results/",
    "backend/data/cache/",
    "backend/data/neuroroute.db",
    "config/mock/",
)


def _is_performance_affecting(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if any(norm.startswith(p) for p in OUTPUT_ARTIFACT_PREFIXES):
        return False
    return norm.startswith("backend/neuroroute/") or norm.startswith("config/")


def check_clean_performance_tree(project_root: Path) -> list[str]:
    """Return list of dirty performance-affecting files (empty if clean)."""
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    dirty: list[str] = []
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            rel = line[3:].strip().split(" -> ")[-1]
            if _is_performance_affecting(rel):
                dirty.append(rel)
    return dirty


_TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".txt"}


def _canonical_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        return raw.replace(b"\r\n", b"\n")
    return raw


def _hash_performance_files(project_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for base in (project_root / "backend" / "neuroroute", project_root / "config"):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(project_root).as_posix()
                if _is_performance_affecting(rel):
                    hashes[rel] = hashlib.sha256(_canonical_bytes(p)).hexdigest()[:16]
    return hashes


def _git_head_commit(project_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def create_freeze_manifest(
    config: AppConfig,
    *,
    mock: bool = True,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Build and write freeze manifest.

    In Phase 3A dev/mock mode (mock=True), writes results/freeze_manifest.mock.json
    and NEVER writes results/freeze_manifest.json (Extra Clarification B).
    """
    if not allow_dirty:
        dirty = check_clean_performance_tree(config.project_root)
        if dirty:
            raise RuntimeError(
                f"Cannot freeze: dirty performance-affecting files: {', '.join(dirty)}"
            )

    meta_path = config.project_root / "backend" / "data" / "eval" / "dataset_meta.json"
    ds_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    models_sanitized = {
        tier: {
            "provider": tcfg.provider,
            "model_id": tcfg.model_id,
            "family": tcfg.family,
            "billing": tcfg.billing,
        }
        for tier, tcfg in config.models.tiers.items()
    }

    from neuroroute.eval.dataset_builder import compute_test_group_hash, load_dataset

    live_test_group_hash = compute_test_group_hash(load_dataset(config.project_root))

    manifest_body: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": "mock_dev" if mock else "live_final",
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_head_commit(config.project_root),
        "dataset_version": ds_meta.get("dataset_version", "unknown"),
        "test_group_hash": live_test_group_hash,
        "models": models_sanitized,
        "retrieval": {
            "bm25_norm_k": config.retrieval.bm25_norm_k,
            "tau_kb": config.retrieval.tau_kb,
            "tau_kb_provisional": config.retrieval.tau_kb_provisional,
        },
        "file_hashes": _hash_performance_files(config.project_root),
    }
    manifest_hash = hashlib.sha256(
        json.dumps(manifest_body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {**manifest_body, "manifest_hash": manifest_hash}

    results_dir = config.project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / ("freeze_manifest.mock.json" if mock else "freeze_manifest.json")
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"path": str(out_path), "manifest": manifest}

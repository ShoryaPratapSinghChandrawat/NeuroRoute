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


class FreezeIntegrityError(RuntimeError):
    """Raised when freeze/clean-tree integrity cannot be safely verified."""


def _is_performance_affecting(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if any(norm.startswith(p) for p in OUTPUT_ARTIFACT_PREFIXES):
        return False
    return norm.startswith("backend/neuroroute/") or norm.startswith("config/")


def check_clean_performance_tree(project_root: Path) -> list[str]:
    """Return list of dirty performance-affecting files (fail-closed on git errors)."""
    if not project_root.exists() or not project_root.is_dir():
        raise FreezeIntegrityError(f"Project root directory does not exist: {project_root}")

    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise FreezeIntegrityError(
            f"Cannot verify clean tree via git status ({type(exc).__name__})."
        ) from exc

    if proc.returncode != 0:
        err_line = (proc.stderr or "").strip().splitlines()
        detail = err_line[0][:160] if err_line else f"exit code {proc.returncode}"
        raise FreezeIntegrityError(f"git status failed ({proc.returncode}): {detail}")

    dirty: list[str] = []
    for line in proc.stdout.splitlines():
        if not line:
            continue
        if len(line) < 4 or line[2] != " ":
            raise FreezeIntegrityError(
                f"Unparseable git status porcelain line: {line[:80]!r}"
            )
        raw_path = line[3:].strip()
        if not raw_path:
            raise FreezeIntegrityError(f"Empty path in git status line: {line[:80]!r}")
        candidates = [part.strip().strip('"') for part in raw_path.split(" -> ")]
        if any(_is_performance_affecting(path) for path in candidates):
            dirty.append(candidates[-1])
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


def _git_head_commit(project_root: Path, *, strict: bool = False) -> str:
    if not project_root.exists() or not project_root.is_dir():
        if strict:
            raise FreezeIntegrityError(f"Project root directory does not exist: {project_root}")
        return "unknown"

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        if strict:
            raise FreezeIntegrityError(
                f"Cannot resolve git HEAD commit ({type(exc).__name__})."
            ) from exc
        return "unknown"

    commit = proc.stdout.strip()
    if proc.returncode != 0 or not commit:
        if strict:
            err_line = (proc.stderr or "").strip().splitlines()
            detail = err_line[0][:160] if err_line else f"exit code {proc.returncode}"
            raise FreezeIntegrityError(f"git rev-parse HEAD failed ({proc.returncode}): {detail}")
        return "unknown"
    return commit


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
            raise FreezeIntegrityError(
                f"Cannot freeze: dirty performance-affecting files: {', '.join(dirty)}"
            )

    git_commit = _git_head_commit(config.project_root, strict=not allow_dirty)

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
        "git_commit": git_commit,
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

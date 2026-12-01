"""Tests for Phase 3A Milestone 7: freeze manifest, preflight, lock lifecycle, and API guard."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from neuroroute.core.config import load_config
from neuroroute.eval.freeze import create_freeze_manifest
from neuroroute.eval.preflight import (
    acquire_test_lock,
    complete_test_lock,
    lock_path_for,
    run_preflight,
)
from neuroroute.main import create_app


def _copy_minimal_repo(tmp_path: Path) -> Path:
    base = load_config().project_root
    (tmp_path / "config" / "prompts").mkdir(parents=True)
    for fn in ("models.yaml", "policy.yaml", "retrieval.yaml"):
        (tmp_path / "config" / fn).write_text(
            (base / "config" / fn).read_text(encoding="utf-8"), encoding="utf-8"
        )
    for pf in (base / "config" / "prompts").glob("*.yaml"):
        (tmp_path / "config" / "prompts" / pf.name).write_text(
            pf.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (tmp_path / "backend" / "data" / "eval").mkdir(parents=True)
    for fn in ("dataset.jsonl", "dataset_meta.json"):
        (tmp_path / "backend" / "data" / "eval" / fn).write_text(
            (base / "backend" / "data" / "eval" / fn).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return tmp_path


def test_freeze_manifest_and_preflight_failed_creates_no_lock(tmp_path: Path) -> None:
    root = _copy_minimal_repo(tmp_path)
    cfg = load_config(project_root=root)

    # Preflight fails when manifest is missing and creates NO lock
    pf_fail = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_fail["ok"] is False
    assert not lock_path_for(root, "live").exists()

    # Create mock freeze manifest -> writes freeze_manifest.mock.json, NOT freeze_manifest.json
    res = create_freeze_manifest(cfg, mock=True, allow_dirty=True)
    assert res["path"].endswith("freeze_manifest.mock.json")
    assert not (root / "results" / "freeze_manifest.json").exists()
    assert res["manifest"]["manifest_hash"]

    # Preflight with deliberate cap below estimate succeeds with warning; --require-complete rejects
    pf_cap = run_preflight(
        cfg, provider_mode="mock", max_live_calls=10, require_complete=False, check_clean_tree=False
    )
    assert pf_cap["ok"] is True
    assert pf_cap["warnings"]

    pf_req = run_preflight(
        cfg, provider_mode="mock", max_live_calls=10, require_complete=True, check_clean_tree=False
    )
    assert pf_req["ok"] is False


def test_lock_lifecycle_mock_separate_and_live_immutable_and_resume(tmp_path: Path) -> None:
    root = _copy_minimal_repo(tmp_path)
    cfg = load_config(project_root=root)
    fm = create_freeze_manifest(cfg, mock=False, allow_dirty=True)
    real_mhash = fm["manifest"]["manifest_hash"]
    assert len(real_mhash) == 64

    # Mock lock is separate from live lock
    mock_lock = acquire_test_lock(root, provider_mode="mock", manifest_hash=real_mhash)
    assert lock_path_for(root, "mock").exists()
    assert not lock_path_for(root, "live").exists()
    assert mock_lock["provider_mode"] == "mock"
    assert mock_lock["manifest_hash"] == real_mhash

    # Acquire LIVE lock (in_progress) -> resume with matching run_id & real manifest hash
    live_lock = acquire_test_lock(root, provider_mode="live", manifest_hash=real_mhash)
    rid = live_lock["run_id"]
    assert live_lock["manifest_hash"] == real_mhash
    assert (
        run_preflight(cfg, provider_mode="live", resume_run_id=rid, check_clean_tree=False)["ok"]
        is True
    )
    resumed = acquire_test_lock(
        root, provider_mode="live", manifest_hash=real_mhash, resume_run_id=rid
    )
    assert resumed["run_id"] == rid
    assert resumed["manifest_hash"] == real_mhash == live_lock["manifest_hash"]
    assert (
        run_preflight(cfg, provider_mode="live", resume_run_id="wrong_id", check_clean_tree=False)[
            "ok"
        ]
        is False
    )

    # Complete LIVE lock -> immutable; cannot be re-run
    complete_test_lock(root, provider_mode="live")
    assert run_preflight(cfg, provider_mode="live", check_clean_tree=False)["ok"] is False
    with pytest.raises(RuntimeError, match="immutable"):
        acquire_test_lock(root, provider_mode="live", manifest_hash="lhash")


@pytest.mark.asyncio
async def test_api_eval_run_rejects_test_split_and_final_even_with_admin_token() -> None:
    cfg = load_config()
    cfg.admin_token = "secret-admin"
    app = create_app(cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_test = await client.post(
            "/api/eval/run",
            json={"split": "test", "final": False},
            headers={"X-Admin-Token": "secret-admin"},
        )
        assert r_test.status_code == 403

        r_final = await client.post(
            "/api/eval/run",
            json={"split": "val", "final": True},
            headers={"X-Admin-Token": "secret-admin"},
        )
        assert r_final.status_code == 403


def test_test_group_hash_sensitivity_and_preflight_mismatch(tmp_path: Path) -> None:
    """Changing or moving a test group changes compute_test_group_hash; preflight fails mismatch."""
    import json

    from neuroroute.eval.dataset_builder import compute_test_group_hash, load_dataset

    cfg = load_config()
    items = load_dataset(cfg.project_root)
    h_orig = compute_test_group_hash(items)

    # Mutate one test item's group_id -> hash must change
    mutated = [it.model_copy(deep=True) for it in items]
    first_test = next(it for it in mutated if it.split == "test")
    orig_gid = first_test.group_id
    first_test.group_id = "mutated_group_id_999"
    assert compute_test_group_hash(mutated) != h_orig

    # Move an entire test group to val -> hash must change
    moved = [it.model_copy(deep=True) for it in items]
    for it in moved:
        if it.group_id == orig_gid:
            it.split = "val"
    assert compute_test_group_hash(moved) != h_orig

    # Preflight must fail when dataset_meta.json has a mismatched test_group_hash
    meta_path = cfg.project_root / "backend" / "data" / "eval" / "dataset_meta.json"
    orig_meta_text = meta_path.read_text(encoding="utf-8")
    try:
        bad_meta = json.loads(orig_meta_text)
        bad_meta["test_group_hash"] = "0000000000000000"
        meta_path.write_text(json.dumps(bad_meta, indent=2) + "\n", encoding="utf-8")
        pf = run_preflight(cfg, provider_mode="mock")
        assert pf["ok"] is False
        assert any("test_group_hash mismatch" in e for e in pf["errors"])
    finally:
        meta_path.write_text(orig_meta_text, encoding="utf-8")


def test_live_freeze_rejects_dirty_tree_and_cli_has_no_allow_dirty(tmp_path: Path) -> None:
    """LIVE freeze must reject a dirty performance-affecting file; CLI exposes no --allow-dirty."""
    import subprocess

    from neuroroute.cli import build_parser

    # Verify --allow-dirty is not reachable from the CLI
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["freeze", "--live", "--allow-dirty"])

    # Initialize a clean git repo in tmp_path, then dirty config/policy.yaml
    root = _copy_minimal_repo(tmp_path)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

    # Dirty a performance-affecting config file
    pol = root / "config" / "policy.yaml"
    pol.write_text(pol.read_text(encoding="utf-8") + "\n# dirty\n", encoding="utf-8")

    cfg = load_config(project_root=root)
    with pytest.raises(RuntimeError, match="dirty"):
        create_freeze_manifest(cfg, mock=False)


def test_preflight_rejects_post_freeze_file_mutation_and_normalizes_crlf(tmp_path: Path) -> None:
    """Freeze hashes normalize CRLF/LF on text files and preflight detects post-freeze drift."""
    import json

    from neuroroute.eval.freeze import _hash_performance_files

    root = _copy_minimal_repo(tmp_path)
    cfg = load_config(project_root=root)
    # Canonical models.yaml LF hash matches freeze_manifest.mock.json even if disk has CRLF
    models_p = root / "config" / "models.yaml"
    models_lf = models_p.read_text(encoding="utf-8").replace("\r\n", "\n")
    models_p.write_bytes(models_lf.replace("\n", "\r\n").encode("utf-8"))
    h_crlf = _hash_performance_files(root)["config/models.yaml"]
    models_p.write_bytes(models_lf.encode("utf-8"))
    h_lf = _hash_performance_files(root)["config/models.yaml"]
    assert h_crlf == h_lf == "cc31c0fc7d4d19f0"

    create_freeze_manifest(cfg, mock=False, allow_dirty=True)
    assert run_preflight(cfg, provider_mode="live", check_clean_tree=False)["ok"] is True

    # Mutate config/policy.yaml after freeze -> preflight MUST fail file_hashes check
    pol = root / "config" / "policy.yaml"
    pol.write_text(pol.read_text(encoding="utf-8") + "\n# post-freeze-edit\n", encoding="utf-8")
    pf_bad = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_bad["ok"] is False
    assert any("file_hashes mismatch" in e for e in pf_bad["errors"])

    # Sanity: manifest JSON still exists and is untouched
    assert json.loads((root / "results" / "freeze_manifest.json").read_text(encoding="utf-8"))

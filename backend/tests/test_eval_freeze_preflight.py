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


def _init_git_repo(root: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)


def _rehash_manifest(man: dict) -> dict:
    import hashlib
    import json

    body = {k: v for k, v in man.items() if k != "manifest_hash"}
    return {
        **body,
        "manifest_hash": hashlib.sha256(
            json.dumps(body, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def test_freeze_and_preflight_fail_closed_on_git_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NR-CODEX-002: missing/failing/timing-out/corrupt git must fail closed."""
    import subprocess

    from neuroroute.eval.freeze import FreezeIntegrityError, check_clean_performance_tree

    root = _copy_minimal_repo(tmp_path)
    cfg = load_config(project_root=root)

    # 1. Non-git directory -> returncode != 0 -> raises FreezeIntegrityError, no manifest written
    with pytest.raises(FreezeIntegrityError, match="git status failed"):
        check_clean_performance_tree(root)
    with pytest.raises(FreezeIntegrityError):
        create_freeze_manifest(cfg, mock=False, allow_dirty=False)
    assert not (root / "results" / "freeze_manifest.json").exists()

    # 2. Missing git binary -> FileNotFoundError -> FreezeIntegrityError
    def _raise_fnf(*args, **kwargs):
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(subprocess, "run", _raise_fnf)
    with pytest.raises(FreezeIntegrityError, match="FileNotFoundError"):
        check_clean_performance_tree(root)

    # 3. OSError -> FreezeIntegrityError
    def _raise_oserror(*args, **kwargs):
        raise OSError("permission denied")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    with pytest.raises(FreezeIntegrityError, match="OSError"):
        check_clean_performance_tree(root)

    # 4. TimeoutExpired -> FreezeIntegrityError
    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=15)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    with pytest.raises(FreezeIntegrityError, match="TimeoutExpired"):
        check_clean_performance_tree(root)

    # 5. Corrupt / unparseable porcelain output -> FreezeIntegrityError
    def _corrupt_proc(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=["git", "status", "--porcelain"],
            returncode=0,
            stdout="CORRUPT_UNPARSEABLE_LINE\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _corrupt_proc)
    with pytest.raises(FreezeIntegrityError, match="Unparseable git status"):
        check_clean_performance_tree(root)

    # 6. run_preflight with check_clean_tree=True captures FreezeIntegrityError cleanly without lock
    pf = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
    assert pf["ok"] is False
    assert any("Clean tree check failed" in err for err in pf["errors"])
    assert not lock_path_for(root, "live").exists()


def test_preflight_strict_manifest_validation_rejects_malformed_and_tampered(
    tmp_path: Path,
) -> None:
    """NR-CODEX-003: strict FreezeManifest validation checks all 10 fields and hashes."""
    import json

    root = _copy_minimal_repo(tmp_path)
    _init_git_repo(root)
    cfg = load_config(project_root=root)

    # Valid clean live freeze passes strict preflight (including check_clean_tree=True)
    fm = create_freeze_manifest(cfg, mock=False, allow_dirty=False)
    manifest_path = Path(fm["path"])
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pf_ok = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
    assert pf_ok["ok"] is True, pf_ok["errors"]
    assert pf_ok["manifest_hash"] == base_manifest["manifest_hash"]

    # Corrupt JSON in manifest -> structured error, ok=False, no lock created
    manifest_path.write_text("{not valid json", encoding="utf-8")
    pf_json = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
    assert pf_json["ok"] is False
    assert any("invalid JSON" in e for e in pf_json["errors"])
    assert not lock_path_for(root, "live").exists()

    # Non-object JSON ([]) -> ok=False
    manifest_path.write_text("[]", encoding="utf-8")
    assert run_preflight(cfg, provider_mode="live", check_clean_tree=True)["ok"] is False

    # Missing every required field one by one
    required_fields = [
        "schema_version",
        "mode",
        "created_at",
        "git_commit",
        "dataset_version",
        "test_group_hash",
        "models",
        "retrieval",
        "file_hashes",
        "manifest_hash",
    ]
    for field in required_fields:
        mutated = dict(base_manifest)
        mutated.pop(field)
        manifest_path.write_text(json.dumps(mutated), encoding="utf-8")
        pf = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
        assert pf["ok"] is False, f"Expected missing '{field}' to fail"

        # Null required field must also fail
        mutated_null = dict(base_manifest)
        mutated_null[field] = None
        manifest_path.write_text(json.dumps(mutated_null), encoding="utf-8")
        pf_null = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
        assert pf_null["ok"] is False, f"Expected null '{field}' to fail"

    # Extra unknown field forbidden
    extra = _rehash_manifest({**base_manifest, "unexpected": "bad"})
    manifest_path.write_text(json.dumps(extra), encoding="utf-8")
    assert run_preflight(cfg, provider_mode="live", check_clean_tree=True)["ok"] is False

    # Wrong schema_version, mode, created_at, git_commit='unknown', mismatched commit
    bad_cases = [
        _rehash_manifest({**base_manifest, "schema_version": "2.0"}),
        _rehash_manifest({**base_manifest, "mode": "mock_dev"}),
        _rehash_manifest({**base_manifest, "created_at": "not-an-iso-timestamp"}),
        _rehash_manifest({**base_manifest, "git_commit": "unknown"}),
        _rehash_manifest({**base_manifest, "git_commit": "deadbeef"}),
        _rehash_manifest({**base_manifest, "dataset_version": ""}),
        _rehash_manifest(
            {
                **base_manifest,
                "retrieval": {**base_manifest["retrieval"], "bm25_norm_k": True},
            }
        ),
        _rehash_manifest(
            {
                **base_manifest,
                "file_hashes": dict(list(base_manifest["file_hashes"].items())[:-1]),
            }
        ),
        {**base_manifest, "manifest_hash": "0" * 64},
    ]
    for idx, case in enumerate(bad_cases):
        manifest_path.write_text(json.dumps(case), encoding="utf-8")
        pf_case = run_preflight(cfg, provider_mode="live", check_clean_tree=True)
        assert pf_case["ok"] is False, f"Case {idx} should fail strict manifest check"
        assert not lock_path_for(root, "live").exists()


def test_f3_adversarial_full_dataset_and_metadata_tampering(tmp_path: Path) -> None:
    """F3: recompute dataset_version from dataset.jsonl LF bytes and reject any tampering."""
    import hashlib
    import json

    root = _copy_minimal_repo(tmp_path)
    _init_git_repo(root)
    cfg = load_config(project_root=root)

    fm = create_freeze_manifest(cfg, mock=False, allow_dirty=False)
    manifest_path = Path(fm["path"])
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Protected eval files must be covered by file_hashes
    assert "backend/data/eval/dataset.jsonl" in base_manifest["file_hashes"]
    assert "backend/data/eval/dataset_meta.json" in base_manifest["file_hashes"]

    ds_path = root / "backend" / "data" / "eval" / "dataset.jsonl"
    meta_path = root / "backend" / "data" / "eval" / "dataset_meta.json"
    orig_ds = ds_path.read_bytes()
    orig_meta = meta_path.read_bytes()
    rows = [json.loads(ln) for ln in orig_ds.decode("utf-8").splitlines() if ln.strip()]

    def _restore() -> None:
        ds_path.write_bytes(orig_ds)
        meta_path.write_bytes(orig_meta)
        manifest_path.write_text(json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8")

    def _write_rows(mutated_rows: list[dict]) -> None:
        ds_path.write_text(
            "\n".join(json.dumps(r) for r in mutated_rows) + "\n", encoding="utf-8"
        )

    # Mutations 1-4: modify query, gold, rubric, and risk while preserving group_id
    mutated_query = [dict(r) for r in rows]
    mutated_query[0]["query"] = mutated_query[0]["query"] + " [tampered]"

    mutated_gold = [dict(r) for r in rows]
    mutated_gold[0]["gold"] = "TAMPERED_GOLD"

    mutated_rubric = [dict(r) for r in rows]
    mutated_rubric[0]["rubric_criteria"] = ["completely different rubric"]

    mutated_other = [dict(r) for r in rows]
    mutated_other[0]["should_abstain"] = not bool(mutated_other[0]["should_abstain"])

    for label, mrows in (
        ("query", mutated_query),
        ("gold", mutated_gold),
        ("rubric", mutated_rubric),
        ("should_abstain", mutated_other),
    ):
        _restore()
        _write_rows(mrows)
        pf = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
        assert pf["ok"] is False, f"{label} mutation must fail preflight"
        assert not lock_path_for(root, "live").exists()

    # Mutation 5: modify ONLY dataset_meta.json dataset_version
    _restore()
    bad_meta = json.loads(orig_meta.decode("utf-8"))
    bad_meta["dataset_version"] = "ffffffffffffffff"
    meta_path.write_text(json.dumps(bad_meta, indent=2) + "\n", encoding="utf-8")
    pf_meta_ver = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_meta_ver["ok"] is False
    assert any("dataset_version" in e for e in pf_meta_ver["errors"])
    assert not lock_path_for(root, "live").exists()

    # Mutation 6: delete dataset_meta.json (never silently skip integrity checks)
    _restore()
    meta_path.unlink()
    pf_no_meta = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_no_meta["ok"] is False
    assert not lock_path_for(root, "live").exists()

    # Mutation 7: mutate dataset + metadata + manifest hashes together to fake agreement
    _restore()
    _write_rows(mutated_query)
    fake_ver = "0123456789abcdef"
    fake_meta = json.loads(orig_meta.decode("utf-8"))
    fake_meta["dataset_version"] = fake_ver
    meta_path.write_text(json.dumps(fake_meta, indent=2) + "\n", encoding="utf-8")
    colluding_hashes = dict(base_manifest["file_hashes"])
    colluding_hashes["backend/data/eval/dataset.jsonl"] = hashlib.sha256(
        ds_path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()[:16]
    colluding_hashes["backend/data/eval/dataset_meta.json"] = hashlib.sha256(
        meta_path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()[:16]
    colluding_man = _rehash_manifest(
        {
            **base_manifest,
            "dataset_version": fake_ver,
            "file_hashes": colluding_hashes,
        }
    )
    manifest_path.write_text(json.dumps(colluding_man, indent=2) + "\n", encoding="utf-8")
    pf_collude = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_collude["ok"] is False
    assert any("dataset_version mismatch" in e for e in pf_collude["errors"])
    assert not lock_path_for(root, "live").exists()

    # Mutation 8: change test-group membership cleanly
    _restore()
    mutated_group = [dict(r) for r in rows]
    for r in mutated_group:
        if r.get("split") == "test":
            r["group_id"] = str(r["group_id"]) + "_shifted"
            break
    _write_rows(mutated_group)
    pf_grp = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_grp["ok"] is False
    assert not lock_path_for(root, "live").exists()

    # Verify deleted dataset.jsonl does NOT auto-rebuild silently
    _restore()
    ds_path.unlink()
    pf_no_ds = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf_no_ds["ok"] is False
    assert not ds_path.exists()
    assert not lock_path_for(root, "live").exists()

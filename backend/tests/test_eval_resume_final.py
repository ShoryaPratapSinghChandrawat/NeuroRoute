"""Tests for SPEC 12Z `eval --resume-final <run_id>` (MOCK fixtures & tmp_path only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from neuroroute.cli import build_parser
from neuroroute.eval.preflight import validate_and_plan_resume_final


def _write_lock(
    path: Path, *, run_id: str, manifest_hash: str, status: str = "in_progress"
) -> None:
    path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "provider_mode": "mock",
                "manifest_hash": manifest_hash,
                "status": status,
            }
        ),
        encoding="utf-8",
    )


def test_cli_eval_and_preflight_accept_resume_final_flag() -> None:
    parser = build_parser()
    ns_eval = parser.parse_args(
        ["eval", "--split", "test", "--final", "--resume-final", "run_abc123"]
    )
    assert ns_eval.resume_final == "run_abc123"
    assert ns_eval.final is True

    ns_pf = parser.parse_args(["preflight", "--resume-final", "run_abc123"])
    assert ns_pf.resume_final == "run_abc123"


def test_resume_final_matches_lock_manifest_and_deduplicates_completed_ids(tmp_path: Path) -> None:
    lock_path = tmp_path / "test_run_lock.mock.json"
    records_path = tmp_path / "runs_adaptive_cold.mock.jsonl"
    _write_lock(lock_path, run_id="run_001", manifest_hash="hash_aaa")
    records_path.write_text(
        json.dumps({"id": "T_001", "ok": True})
        + "\n"
        + json.dumps({"id": "T_002", "ok": True})
        + "\n",
        encoding="utf-8",
    )

    plan = validate_and_plan_resume_final(
        lock_path=lock_path,
        manifest_hash="hash_aaa",
        resume_run_id="run_001",
        existing_records_path=records_path,
        candidate_ids=["T_001", "T_002", "T_003", "T_004"],
        preflight_ok=True,
        is_final=True,
    )
    assert plan["run_id"] == "run_001"
    assert plan["manifest_hash"] == "hash_aaa"
    assert plan["completed_ids"] == ["T_001", "T_002"]
    assert plan["remaining_ids"] == ["T_003", "T_004"]


def test_resume_final_rejects_mismatched_manifest_run_id_or_bypassed_guards(tmp_path: Path) -> None:
    lock_path = tmp_path / "test_run_lock.mock.json"
    _write_lock(lock_path, run_id="run_001", manifest_hash="hash_aaa")

    # Different manifest hash rejected
    with pytest.raises(ValueError, match="Manifest hash mismatch"):
        validate_and_plan_resume_final(
            lock_path=lock_path,
            manifest_hash="hash_DIFFERENT",
            resume_run_id="run_001",
            existing_records_path=None,
            candidate_ids=["T_001"],
            preflight_ok=True,
            is_final=True,
        )

    # Mismatched run_id rejected
    with pytest.raises(ValueError, match="Resume run_id mismatch"):
        validate_and_plan_resume_final(
            lock_path=lock_path,
            manifest_hash="hash_aaa",
            resume_run_id="run_WRONG",
            existing_records_path=None,
            candidate_ids=["T_001"],
            preflight_ok=True,
            is_final=True,
        )

    # Cannot bypass preflight
    with pytest.raises(ValueError, match="preflight"):
        validate_and_plan_resume_final(
            lock_path=lock_path,
            manifest_hash="hash_aaa",
            resume_run_id="run_001",
            existing_records_path=None,
            candidate_ids=["T_001"],
            preflight_ok=False,
            is_final=True,
        )

    # Cannot bypass --final
    with pytest.raises(ValueError, match="--final"):
        validate_and_plan_resume_final(
            lock_path=lock_path,
            manifest_hash="hash_aaa",
            resume_run_id="run_001",
            existing_records_path=None,
            candidate_ids=["T_001"],
            preflight_ok=True,
            is_final=False,
        )


def _make_synthetic_final_repo(tmp_path: Path) -> Path:
    import subprocess

    from neuroroute.core.config import load_config
    from neuroroute.eval.dataset_builder import (
        compute_dataset_version_from_file,
        compute_test_group_hash,
        load_dataset,
    )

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

    (tmp_path / "backend" / "data" / "kb_docs").mkdir(parents=True)
    (tmp_path / "backend" / "data" / "kb_docs" / "sample.md").write_text(
        "# Zentara Policy\nStandard return window is 30 days.\n", encoding="utf-8"
    )
    (tmp_path / "backend" / "data" / "eval").mkdir(parents=True)
    syn_items = [
        {
            "id": "SYN_TR_1",
            "group_id": "g_tr_1",
            "split": "train",
            "category": "A",
            "risk": "low",
            "query": "Compute 2 + 2.",
            "gold": "4",
            "grader": "numeric",
            "should_abstain": False,
        },
        {
            "id": "SYN_VA_1",
            "group_id": "g_va_1",
            "split": "val",
            "category": "A",
            "risk": "low",
            "query": "Compute 3 + 3.",
            "gold": "6",
            "grader": "numeric",
            "should_abstain": False,
        },
        {
            "id": "SYN_TE_1",
            "group_id": "g_te_1",
            "split": "test",
            "category": "A",
            "risk": "low",
            "query": "Compute 10 + 5.",
            "gold": "15",
            "grader": "numeric",
            "should_abstain": False,
        },
        {
            "id": "SYN_TE_2",
            "group_id": "g_te_2",
            "split": "test",
            "category": "A",
            "risk": "low",
            "query": "Compute 20 + 7.",
            "gold": "27",
            "grader": "numeric",
            "should_abstain": False,
        },
    ]
    ds_file = tmp_path / "backend" / "data" / "eval" / "dataset.jsonl"
    ds_file.write_text("\n".join(json.dumps(x) for x in syn_items) + "\n", encoding="utf-8")
    all_items = load_dataset(tmp_path)
    tgh = compute_test_group_hash(all_items)
    ds_ver = compute_dataset_version_from_file(ds_file)
    meta = {"dataset_version": ds_ver, "test_group_hash": tgh}
    (tmp_path / "backend" / "data" / "eval" / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    return tmp_path


def test_final_test_cli_lifecycle_isolated_dry_run_partial_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """NR-CODEX-001: dedicated final-test CLI path with dry-run, cap, partial, and resume."""
    import neuroroute.cli as cli_mod
    import neuroroute.eval.oracle as oracle_mod
    import neuroroute.eval.retrieval_cal as cal_mod
    import neuroroute.eval.run_eval as run_eval_mod
    from neuroroute.components.retriever import HybridRetriever
    from neuroroute.core.config import load_config
    from neuroroute.eval.freeze import create_freeze_manifest
    from neuroroute.eval.preflight import acquire_test_lock, complete_test_lock, lock_path_for
    from neuroroute.providers.registry import ProviderRegistry

    root = _make_synthetic_final_repo(tmp_path)
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")

    # Forbidden validation/tuning helpers MUST never be called by final test path
    def _forbidden(*args, **kwargs):
        raise AssertionError("Validation/calibration/oracle called on final test CLI path!")

    monkeypatch.setattr(cal_mod, "calibrate_retrieval", _forbidden)
    monkeypatch.setattr(oracle_mod, "run_oracle", _forbidden)
    monkeypatch.setattr(run_eval_mod, "tune_policy_on_validation", _forbidden)
    monkeypatch.setattr(run_eval_mod, "run_full_validation_eval", _forbidden)

    # 1. split=test without --final rejected
    assert cli_mod.main(["eval", "--split", "test"]) == 2
    # 2. --resume-final without --final rejected
    assert cli_mod.main(["eval", "--split", "test", "--resume-final", "run_abc"]) == 2
    # 3. Preflight fails before freeze manifest exists -> no lock created
    assert cli_mod.main(["eval", "--split", "test", "--final"]) == 2
    assert not lock_path_for(root, "mock").exists()

    cfg = load_config(project_root=root)
    pol_before = (root / "config" / "policy.yaml").read_text(encoding="utf-8")
    ret_before = (root / "config" / "retrieval.yaml").read_text(encoding="utf-8")
    create_freeze_manifest(cfg, mock=True, allow_dirty=False)

    # 4. --dry-run counts ONLY split=test items, creates NO lock, mutates NO configs
    capsys.readouterr()
    assert cli_mod.main(["eval", "--split", "test", "--final", "--dry-run"]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["split"] == "test"
    assert dry_out["dry_run"] is True
    assert dry_out["items"] == 2
    assert not lock_path_for(root, "mock").exists()
    assert (root / "config" / "policy.yaml").read_text(encoding="utf-8") == pol_before
    assert (root / "config" / "retrieval.yaml").read_text(encoding="utf-8") == ret_before

    # 5. --require-complete rejects cap below estimate without lock
    assert (
        cli_mod.main(
            ["eval", "--split", "test", "--final", "--require-complete", "--max-live-calls", "1"]
        )
        == 2
    )
    assert not lock_path_for(root, "mock").exists()

    # 6. Capped partial run (--max-live-calls 1) executes 1 item and leaves lock in_progress
    capsys.readouterr()
    assert (
        cli_mod.main(["eval", "--split", "test", "--final", "--max-live-calls", "1"]) == 0
    )
    part_out = json.loads(capsys.readouterr().out)
    assert part_out["status"] == "PARTIAL"
    assert part_out["split"] == "test"
    lock_p = lock_path_for(root, "mock")
    lock_partial = json.loads(lock_p.read_text(encoding="utf-8"))
    assert lock_partial["status"] == "in_progress"
    assert lock_partial["completed_at"] is None
    run_id = lock_partial["run_id"]

    # 7. Running again without --resume-final fails preflight; wrong run_id fails preflight
    assert cli_mod.main(["eval", "--split", "test", "--final"]) == 2
    assert (
        cli_mod.main(["eval", "--split", "test", "--final", "--resume-final", "wrong_id"]) == 2
    )

    # 8. Resume via --resume-final <run_id> finishes cleanly without duplicates
    capsys.readouterr()
    assert (
        cli_mod.main(["eval", "--split", "test", "--final", "--resume-final", run_id]) == 0
    )
    done_out = json.loads(capsys.readouterr().out)
    assert done_out["status"] == "COMPLETED"
    lock_done = json.loads(lock_p.read_text(encoding="utf-8"))
    assert lock_done["status"] == "completed"
    assert lock_done["completed_at"] is not None

    # Every evaluated mode contains ONLY test IDs (zero duplicates, zero train/val leakage)
    final_dir = root / "results" / "final_mock"
    for p in final_dir.glob("runs_*.mock.jsonl"):
        recs = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ids = [r["id"] for r in recs]
        assert ids == ["SYN_TE_1", "SYN_TE_2"], f"Unexpected IDs in {p.name}: {ids}"
        assert all(r["completed"] is True for r in recs)

    summary = json.loads((final_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "test"
    assert not (root / "results" / "summary.json").exists()

    # 9. Exception during mode leaves lock in_progress
    lock_p.unlink()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        root / "backend" / "data" / "kb_docs",
        root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()
    orig_grade = run_eval_mod.grade_item

    async def _boom_on_second(*args, **kwargs):
        if kwargs.get("item") and kwargs["item"].id == "SYN_TE_2":
            raise RuntimeError("simulated mid-mode crash")
        return await orig_grade(*args, **kwargs)

    monkeypatch.setattr(run_eval_mod, "grade_item", _boom_on_second)
    import asyncio

    with pytest.raises(RuntimeError, match="simulated mid-mode crash"):
        asyncio.run(
            run_eval_mod.run_final_test_eval(
                cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
            )
        )
    crashed_lock = json.loads(lock_p.read_text(encoding="utf-8"))
    assert crashed_lock["status"] == "in_progress"
    # Item 1 was already persisted before the crash on item 2
    partial_path = final_dir / "runs_fixed_small.mock.jsonl"
    partial_recs = [
        json.loads(ln)
        for ln in partial_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["id"] for r in partial_recs if r.get("completed")] == ["SYN_TE_1"]

    # 10. Completed LIVE lock blocks re-run at CLI level
    live_fm = create_freeze_manifest(cfg, mock=False, allow_dirty=False)
    acquire_test_lock(
        root,
        provider_mode="live",
        manifest_hash=live_fm["manifest"]["manifest_hash"],
    )
    complete_test_lock(root, provider_mode="live")
    assert cli_mod.main(["eval", "--split", "test", "--final", "--live"]) == 2

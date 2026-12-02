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


def test_f1_cross_process_locking_concurrent_resume_crash_and_report_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: OS cross-process exclusive guard, concurrent resume block, crash release, report gate."""
    import asyncio
    import os
    import subprocess
    import sys
    import time

    import neuroroute.eval.preflight as pf_mod
    import neuroroute.eval.report as report_mod
    import neuroroute.eval.run_eval as run_eval_mod
    from neuroroute.components.retriever import HybridRetriever
    from neuroroute.core.config import load_config
    from neuroroute.eval.freeze import create_freeze_manifest
    from neuroroute.eval.preflight import lock_path_for
    from neuroroute.providers.registry import ProviderRegistry

    root = _make_synthetic_final_repo(tmp_path)
    cfg = load_config(project_root=root)
    create_freeze_manifest(cfg, mock=True, allow_dirty=False)

    backend_dir = str(Path(__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": backend_dir,
        "NEUROROUTE_ROOT": str(root),
        "NEUROROUTE_PROVIDER_MODE": "mock",
    }

    # Helper child script that acquires final eval and waits at a barrier file during mode eval
    child_code = """
import asyncio, os, pathlib, time
import neuroroute.eval.run_eval as re_mod
from neuroroute.core.config import load_config
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.components.retriever import HybridRetriever

cfg = load_config()
reg = ProviderRegistry(cfg)
ret = HybridRetriever(
    cfg.project_root / 'backend/data/kb_docs',
    cfg.project_root / 'backend/data/index',
    cfg.retrieval,
)
ret.load_or_build()
ready_file = pathlib.Path(os.environ['READY_FILE'])
go_file = pathlib.Path(os.environ['GO_FILE'])
resume_id = os.environ.get('RESUME_ID') or None
orig_eval = re_mod.run_mode_evaluation

async def gated_mode(*args, **kwargs):
    ready_file.write_text('ready', encoding='utf-8')
    deadline = time.time() + 15
    while not go_file.exists() and time.time() < deadline:
        await asyncio.sleep(0.05)
    return await orig_eval(*args, **kwargs)

re_mod.run_mode_evaluation = gated_mode
res = asyncio.run(re_mod.run_final_test_eval(
    cfg, reg, ret, provider_mode='mock', modes=['fixed_small'], resume_run_id=resume_id
))
print(res['status'])
"""

    def _wait_ready(p: Path) -> None:
        deadline = time.time() + 15.0
        while not p.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert p.exists(), f"Timed out waiting for child process signal {p}"

    # 1. Two independent processes cannot start the same final evaluation simultaneously
    ready1 = tmp_path / "ready1"
    go1 = tmp_path / "go1"
    p1 = subprocess.Popen(
        [sys.executable, "-c", child_code],
        env={**env, "READY_FILE": str(ready1), "GO_FILE": str(go1)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(ready1)
        # Competing process 2 must fail immediately due to exclusive lock / in-progress state
        p2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "neuroroute.cli",
                "eval",
                "--split",
                "test",
                "--final",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert p2.returncode == 2
        go1.write_text("go", encoding="utf-8")
        out1, err1 = p1.communicate(timeout=20)
        assert p1.returncode == 0, f"p1 failed: {err1}"
        assert "COMPLETED" in out1
    finally:
        if p1.poll() is None:
            p1.kill()
            p1.wait()

    # Reset mock lock/results for resume & crash tests (leave live lock untouched)
    mock_lock_p = lock_path_for(root, "mock")
    final_dir = root / "results" / "final_mock"
    if mock_lock_p.exists():
        mock_lock_p.unlink()
    for jf in final_dir.glob("runs_*.jsonl"):
        jf.unlink()

    # 2. Create partial in_progress run (--max-live-calls 1) via CLI subprocess
    partial_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "neuroroute.cli",
            "eval",
            "--split",
            "test",
            "--final",
            "--max-live-calls",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert partial_proc.returncode == 0, partial_proc.stderr
    run_id = json.loads(mock_lock_p.read_text(encoding="utf-8"))["run_id"]

    # 3. Concurrent resume attempts: Process A resumes & pauses, Process B cannot also resume
    ready_r = tmp_path / "ready_r"
    go_r = tmp_path / "go_r"
    pa = subprocess.Popen(
        [sys.executable, "-c", child_code],
        env={**env, "READY_FILE": str(ready_r), "GO_FILE": str(go_r), "RESUME_ID": run_id},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(ready_r)
        pb = subprocess.run(
            [
                sys.executable,
                "-m",
                "neuroroute.cli",
                "eval",
                "--split",
                "test",
                "--final",
                "--resume-final",
                run_id,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert pb.returncode == 2
        go_r.write_text("go", encoding="utf-8")
        out_a, err_a = pa.communicate(timeout=20)
        assert pa.returncode == 0, f"pa failed: {err_a}"
        assert "COMPLETED" in out_a
    finally:
        if pa.poll() is None:
            pa.kill()
            pa.wait()

    # Verify zero duplicate records after resumed completion
    runs_small_path = final_dir / "runs_fixed_small.mock.jsonl"
    recs = [
        json.loads(ln)
        for ln in runs_small_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["id"] for r in recs] == ["SYN_TE_1", "SYN_TE_2"]

    # 4. Process crash (kill) releases OS exclusive guard automatically so resume works cleanly
    mock_lock_p.unlink()
    for jf in final_dir.glob("runs_*.jsonl"):
        jf.unlink()
    ready_c = tmp_path / "ready_c"
    go_c = tmp_path / "go_c"
    pc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        env={**env, "READY_FILE": str(ready_c), "GO_FILE": str(go_c)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_ready(ready_c)
    pc.kill()
    pc.wait(timeout=10)
    crash_run_id = json.loads(mock_lock_p.read_text(encoding="utf-8"))["run_id"]
    # Resume immediately in fresh process -> must NOT hang or fail with stale lock
    res_after_crash = subprocess.run(
        [
            sys.executable,
            "-m",
            "neuroroute.cli",
            "eval",
            "--split",
            "test",
            "--final",
            "--resume-final",
            crash_run_id,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_after_crash.returncode == 0, res_after_crash.stderr
    assert json.loads(mock_lock_p.read_text(encoding="utf-8"))["status"] == "completed"

    # 5. Report failure leaves lock in_progress; successful report happens BEFORE complete_test_lock
    mock_lock_p.unlink()
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        root / "backend/data/kb_docs", root / "backend/data/index", cfg.retrieval
    )
    ret.load_or_build()

    def _report_boom(*args, **kwargs):
        raise RuntimeError("report write failed")

    monkeypatch.setattr(report_mod, "generate_report", _report_boom)
    with pytest.raises(RuntimeError, match="report write failed"):
        asyncio.run(
            run_eval_mod.run_final_test_eval(
                cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
            )
        )
    lock_after_rep_err = json.loads(mock_lock_p.read_text(encoding="utf-8"))
    assert lock_after_rep_err["status"] == "in_progress"
    assert lock_after_rep_err["completed_at"] is None
    res_run_id = lock_after_rep_err["run_id"]

    # Verify exact ordering: generate_report -> verify -> complete_test_lock
    monkeypatch.undo()
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    events: list[str] = []
    orig_gen = report_mod.generate_report
    orig_complete = pf_mod.complete_test_lock

    def _tracked_gen(*args, **kwargs):
        events.append("generate_report")
        return orig_gen(*args, **kwargs)

    def _tracked_complete(*args, **kwargs):
        events.append("complete_test_lock")
        return orig_complete(*args, **kwargs)

    monkeypatch.setattr(report_mod, "generate_report", _tracked_gen)
    monkeypatch.setattr(pf_mod, "complete_test_lock", _tracked_complete)
    done = asyncio.run(
        run_eval_mod.run_final_test_eval(
            cfg,
            reg,
            ret,
            provider_mode="mock",
            modes=["fixed_small"],
            resume_run_id=res_run_id,
        )
    )
    assert done["status"] == "COMPLETED"
    assert events == ["generate_report", "complete_test_lock"]

    # Live lock file was never created during mock tests
    assert not lock_path_for(root, "live").exists()


def _replace_with_v2_dataset_and_manifest(root: Path) -> str:
    """Replace synthetic dataset/meta/manifest with a valid, consistent V2 snapshot."""
    import subprocess

    from neuroroute.core.config import load_config
    from neuroroute.eval.dataset_builder import (
        compute_dataset_version_from_file,
        compute_test_group_hash,
        load_dataset,
    )
    from neuroroute.eval.freeze import create_freeze_manifest

    v2_items = [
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
            "id": "V2_TE_101",
            "group_id": "g_v2_101",
            "split": "test",
            "category": "A",
            "risk": "low",
            "query": "Compute 100 + 1.",
            "gold": "101",
            "grader": "numeric",
            "should_abstain": False,
        },
        {
            "id": "V2_TE_202",
            "group_id": "g_v2_202",
            "split": "test",
            "category": "A",
            "risk": "low",
            "query": "Compute 200 + 2.",
            "gold": "202",
            "grader": "numeric",
            "should_abstain": False,
        },
    ]
    ds_file = root / "backend" / "data" / "eval" / "dataset.jsonl"
    ds_file.write_text("\n".join(json.dumps(x) for x in v2_items) + "\n", encoding="utf-8")
    all_v2 = load_dataset(root)
    meta_v2 = {
        "dataset_version": compute_dataset_version_from_file(ds_file),
        "test_group_hash": compute_test_group_hash(all_v2),
    }
    (root / "backend" / "data" / "eval" / "dataset_meta.json").write_text(
        json.dumps(meta_v2, indent=2) + "\n", encoding="utf-8"
    )
    subprocess.run(
        [
            "git",
            "add",
            "backend/data/eval/dataset.jsonl",
            "backend/data/eval/dataset_meta.json",
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "v2 dataset"], cwd=root, check=True)
    cfg = load_config(project_root=root)
    v2_manifest = create_freeze_manifest(cfg, mock=True, allow_dirty=False)["manifest"]
    return str(v2_manifest["manifest_hash"])


def test_f1_in_guard_snapshot_reload_prevents_stale_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 F1: run_final_test_eval reloads and verifies dataset INSIDE ExclusiveProcessGuard."""
    import asyncio

    import neuroroute.eval.preflight as pf_mod
    import neuroroute.eval.run_eval as run_eval_mod
    from neuroroute.components.retriever import HybridRetriever
    from neuroroute.core.config import load_config
    from neuroroute.eval.freeze import create_freeze_manifest
    from neuroroute.eval.preflight import lock_path_for
    from neuroroute.providers.registry import ProviderRegistry

    root = _make_synthetic_final_repo(tmp_path)
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    cfg = load_config(project_root=root)
    v1_manifest = create_freeze_manifest(cfg, mock=True, allow_dirty=False)["manifest"]
    v1_manifest_hash = str(v1_manifest["manifest_hash"])
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(root / "backend/data/kb_docs", root / "backend/data/index", cfg.retrieval)
    ret.load_or_build()

    # Scenario A: Swap dataset + meta + manifest AFTER pre-guard preflight, BEFORE guarded preflight
    swapped_manifest_holder: dict[str, str] = {}
    orig_guard_enter = pf_mod.ExclusiveProcessGuard.__enter__

    def _swap_on_guard_enter(self):
        if not swapped_manifest_holder:
            swapped_manifest_holder["v2_hash"] = _replace_with_v2_dataset_and_manifest(root)
        return orig_guard_enter(self)

    monkeypatch.setattr(pf_mod.ExclusiveProcessGuard, "__enter__", _swap_on_guard_enter)
    res_a = asyncio.run(
        run_eval_mod.run_final_test_eval(
            cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
        )
    )
    assert res_a["status"] == "COMPLETED"
    v2_hash = swapped_manifest_holder["v2_hash"]
    assert v2_hash != v1_manifest_hash
    # Lock MUST bind to V2 manifest, and evaluated records MUST ONLY be V2 items (not SYN_TE_1/2)
    assert res_a["lock"]["manifest_hash"] == v2_hash
    runs_file = root / "results" / "final_mock" / "runs_fixed_small.mock.jsonl"
    eval_ids = [
        json.loads(ln)["id"]
        for ln in runs_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert eval_ids == ["V2_TE_101", "V2_TE_202"]
    assert "SYN_TE_1" not in eval_ids and "SYN_TE_2" not in eval_ids

    # Scenario B: If in-guard load_dataset returns a stale snapshot vs guarded preflight manifest,
    # run_final_test_eval fails closed BEFORE acquiring lock or marking complete.
    monkeypatch.undo()
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    mock_lock_p = lock_path_for(root, "mock")
    if mock_lock_p.exists():
        mock_lock_p.unlink()
    if runs_file.exists():
        runs_file.unlink()

    stale_v1_items = run_eval_mod.load_dataset(root, allow_build=False)
    for it in stale_v1_items:
        if it.split == "test":
            it.id = it.id.replace("V2_TE_", "STALE_TE_")
    calls_in_load = {"n": 0}
    orig_load_in_mod = run_eval_mod.load_dataset

    def _stale_load(*args, **kwargs):
        calls_in_load["n"] += 1
        return stale_v1_items

    monkeypatch.setattr(run_eval_mod, "load_dataset", _stale_load)
    # Guarded preflight sees real V2 file via preflight.load_dataset, while in-guard reload sees
    # stale snapshot -> MUST reject snapshot mismatch and leave lock absent / incomplete!
    res_b = asyncio.run(
        run_eval_mod.run_final_test_eval(
            cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
        )
    )
    assert calls_in_load["n"] >= 1
    assert res_b["status"] == "PREFLIGHT_FAILED"
    assert any("snapshot mismatch" in e.lower() for e in res_b["preflight"]["errors"])
    assert not mock_lock_p.exists()
    assert not runs_file.exists()
    _ = orig_load_in_mod



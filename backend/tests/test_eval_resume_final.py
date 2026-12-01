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

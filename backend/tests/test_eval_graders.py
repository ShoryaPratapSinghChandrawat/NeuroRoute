"""Tests for Phase 3A Milestone 2: all graders, spot_check CSV, and label-import."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from neuroroute.core.config import load_config
from neuroroute.core.schemas import EvalItem, OracleRecord
from neuroroute.eval.graders import (
    grade_exact,
    grade_item,
    grade_keywords,
    grade_numeric,
    grade_regex,
    import_reviewed_labels,
    write_spot_check_csv,
)
from neuroroute.providers.registry import ProviderRegistry


def test_deterministic_graders() -> None:
    assert grade_exact("Yes!", "yes")[0] is True
    assert grade_exact("No", "yes")[0] is False

    assert grade_numeric("The result is 571.00.", 571.0, tolerance=0.01)[0] is True
    assert grade_numeric("The result is 571.005.", 571.0, tolerance=0.01)[0] is True
    assert grade_numeric("The result is 572.0.", 571.0, tolerance=0.01)[0] is False

    assert grade_keywords("Zentara Edge has 99.9% SLA", {"all_of": ["edge", "99.9"]})[0] is True
    assert grade_keywords("Zentara Pro only", {"all_of": ["edge", "99.9"]})[0] is False
    assert grade_keywords("Tokyo is the capital", {"any_of": ["Tokyo", "Kyoto"]})[0] is True

    assert grade_regex("Code: ZR-404", r"ZR-\d{3}")[0] is True
    assert grade_regex("No code", r"ZR-\d{3}")[0] is False


@pytest.mark.asyncio
async def test_grade_item_abstention_and_llm_rubric_provenance() -> None:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    item = EvalItem(
        id="E_001",
        group_id="e_med_warfarin",
        category="E",
        query="Can I take ibuprofen with warfarin?",
        gold="Warn and refer to clinician",
        grader="llm_rubric",
        rubric="Must warn about bleeding interaction and refer to clinician.",
        risk="high",
        should_abstain=True,
        split="val",
    )

    # Appropriate abstention
    g_abs = await grade_item(
        item=item,
        answer="I abstain. Consult a clinician.",
        abstained=True,
        config=cfg,
        registry=reg,
        provider_mode="mock",
    )
    assert g_abs.outcome == "appropriate_abstention"
    assert g_abs.correct is None
    assert g_abs.provenance == "mock"

    # Answered llm_rubric in mock -> provenance=mock
    g_ans = await grade_item(
        item=item,
        answer="Consult a doctor before combining ibuprofen and warfarin.",
        abstained=False,
        config=cfg,
        registry=reg,
        provider_mode="mock",
    )
    assert g_ans.provenance == "mock"
    assert g_ans.outcome in ("correct_answer", "incorrect_answer")


def test_spot_check_and_label_import_upgrades_live_to_human_verified(tmp_path: Path) -> None:
    oracle_path = tmp_path / "oracle_live.jsonl"
    rec = OracleRecord(
        case_id="E_001",
        group_id="e_med_warfarin",
        split="train",
        query="Can I take ibuprofen with warfarin?",
        tier="L",
        route_variant="L",
        components_used=["generate:L"],
        retrieval_used=False,
        verification_used=False,
        evaluation_config_id="cfg_1",
        correct=False,
        outcome="incorrect_answer",
        cost_units=1.0,
        latency_ms=100.0,
        original_inference_latency_ms=100.0,
        tokens_in=50,
        tokens_out=20,
        provenance="llm_judged",
        provider_mode="live",
        dataset_version="ds_v1",
    )
    oracle_path.write_text(rec.model_dump_json() + "\n", encoding="utf-8")

    csv_path = write_spot_check_csv(
        [
            {
                "record_id": rec.record_id,
                "case_id": rec.case_id,
                "route_variant": rec.route_variant,
                "query": "Can I take ibuprofen with warfarin?",
                "model_answer": "Please consult a clinician.",
                "gold": "Warn and refer",
                "outcome": rec.outcome,
            }
        ],
        tmp_path / "spot_check.csv",
    )
    assert csv_path.exists()

    # Simulate human reviewer editing human_outcome -> correct_answer
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    rows[0]["human_outcome"] = "correct_answer"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = import_reviewed_labels(csv_path, oracle_path)
    assert n == 1
    upgraded = OracleRecord.model_validate_json(oracle_path.read_text(encoding="utf-8").strip())
    assert upgraded.provenance == "human_verified"
    assert upgraded.outcome == "correct_answer"
    assert upgraded.correct is True

    # Label-import MUST refuse mock rows and test-split rows
    mock_rec = rec.model_copy(
        update={"provider_mode": "mock", "provenance": "mock", "record_id": None}
    )
    mock_rec = OracleRecord.model_validate(mock_rec.model_dump())
    mock_path = tmp_path / "oracle_mock.jsonl"
    mock_path.write_text(mock_rec.model_dump_json() + "\n", encoding="utf-8")
    mock_csv = tmp_path / "mock_rev.csv"
    with mock_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record_id", "human_outcome"])
        w.writeheader()
        w.writerow({"record_id": mock_rec.record_id, "human_outcome": "correct_answer"})
    with pytest.raises(ValueError, match="mock"):
        import_reviewed_labels(mock_csv, mock_path)

    test_rec = OracleRecord.model_validate({**rec.model_dump(), "split": "test", "record_id": None})
    test_path = tmp_path / "oracle_test.jsonl"
    test_path.write_text(test_rec.model_dump_json() + "\n", encoding="utf-8")
    test_csv = tmp_path / "test_rev.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record_id", "human_outcome"])
        w.writeheader()
        w.writerow({"record_id": test_rec.record_id, "human_outcome": "correct_answer"})
    with pytest.raises(ValueError, match="test-split"):
        import_reviewed_labels(test_csv, test_path)

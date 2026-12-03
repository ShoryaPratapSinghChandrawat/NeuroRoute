"""Product Sprint 1 — Workload Lab end-to-end offline tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import (
    ErrorCode,
    NeuroRouteError,
    QueryRequest,
    QueryResponse,
)
from neuroroute.main import create_app
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore
from neuroroute.workloads.replay import WorkloadReplayService
from neuroroute.workloads.schemas import WorkloadCollectionDetail
from neuroroute.workloads.validation import (
    MAX_IMPORT_BYTES,
    MAX_IMPORT_RECORDS,
    build_sample_workload_records,
    compute_collection_hash,
    validate_jsonl_import,
)


def _make_offline_client(tmp_path: Path) -> TestClient:
    cfg = load_config()
    cfg.provider_mode = "mock"
    app = create_app(cfg)
    # Isolate SQLite DB in tmp_path so tests never pollute repo neuroroute.db
    isolated_store = RunStore(tmp_path / "workload_test.db")
    app.state.store = isolated_store
    # Re-wire workloads router with isolated store
    from neuroroute.api.routes_workloads import build_workloads_router

    app.router.routes = [
        r for r in app.router.routes if not getattr(r, "path", "").startswith("/api/workloads")
    ]
    app.include_router(
        build_workloads_router(cfg, app.state.registry, app.state.retriever, isolated_store)
    )
    return TestClient(app)


def test_jsonl_validation_valid_invalid_duplicate_secret_and_oversized() -> None:
    """Validate JSONL parsing, invalid records, duplicates, secret rejection, and size limits."""
    valid_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "workload_id": "w-1",
                    "category": "faq",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    "expected_answer": "Paris",
                }
            ),
            json.dumps(
                {
                    "workload_id": "w-2",
                    "category": "math",
                    "query": "Compute 2 + 2.",
                    "evaluation_criteria": {"grader": "numeric", "expected": 4},
                }
            ),
        ]
    )
    ok = validate_jsonl_import(valid_jsonl)
    assert ok.can_import is True
    assert ok.valid_count == 2
    assert ok.invalid_count == 0
    assert ok.content_sha256 is not None

    # Mixed invalid JSON, duplicate ID, and embedded API key secret
    bad_jsonl = "\n".join(
        [
            json.dumps({"workload_id": "dup-1", "messages": [{"role": "user", "content": "Hi"}]}),
            json.dumps({"workload_id": "dup-1", "messages": [{"role": "user", "content": "Hi 2"}]}),
            "{not valid json",
            json.dumps(
                {
                    "workload_id": "sec-1",
                    "messages": [
                        {"role": "user", "content": "My key is sk-proj-1234567890abcdef123456"}
                    ],
                }
            ),
        ]
    )
    bad = validate_jsonl_import(bad_jsonl)
    assert bad.can_import is False
    assert bad.valid_count == 1
    assert bad.invalid_count == 3
    codes = {iss.code for iss in bad.issues}
    assert {"duplicate_workload_id", "invalid_json", "credential_detected"} <= codes

    # Oversized payload
    oversized = "a" * (MAX_IMPORT_BYTES + 10)
    res_big = validate_jsonl_import(oversized)
    assert res_big.can_import is False
    assert res_big.issues[0].code == "payload_too_large"

    # Too many records
    many_lines = "\n".join(
        json.dumps({"workload_id": f"w-{i}", "messages": [{"role": "user", "content": "ok"}]})
        for i in range(MAX_IMPORT_RECORDS + 5)
    )
    res_many = validate_jsonl_import(many_lines)
    assert res_many.can_import is False
    assert any(i.code == "too_many_records" for i in res_many.issues)


def test_collection_crud_export_and_replay_persistence_end_to_end(tmp_path: Path) -> None:
    """Full end-to-end user journey: sample/import -> export -> replay -> persist -> reload."""
    client = _make_offline_client(tmp_path)

    # 1. Seed built-in sample collection
    r_sample = client.post("/api/workloads/collections/sample")
    assert r_sample.status_code == 200
    sample = r_sample.json()
    assert sample["is_sample"] is True
    assert sample["record_count"] == 6

    # 2. Preview + create custom collection
    jsonl_payload = "\n".join(
        [
            json.dumps(
                {
                    "workload_id": "custom-1",
                    "category": "general_faq",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    "expected_answer": "Paris",
                    "evaluation_criteria": {"grader": "exact", "expected": "Paris"},
                }
            ),
            json.dumps(
                {
                    "workload_id": "custom-2",
                    "category": "ungraded_design",
                    "messages": [{"role": "user", "content": "Compare TCP and UDP briefly."}],
                }
            ),
        ]
    )
    r_prev = client.post("/api/workloads/collections/preview", json={"jsonl_text": jsonl_payload})
    assert r_prev.status_code == 200
    assert r_prev.json()["can_import"] is True

    r_create = client.post(
        "/api/workloads/collections",
        json={
            "name": "Custom Triage Set",
            "description": "Sanitized unit-test collection",
            "jsonl_text": jsonl_payload,
        },
    )
    assert r_create.status_code == 201
    col = r_create.json()
    col_id = col["collection_id"]
    assert col["record_count"] == 2

    # 3. Export in documented JSONL format and re-validate
    r_exp = client.get(f"/api/workloads/collections/{col_id}/export")
    assert r_exp.status_code == 200
    revalidated = validate_jsonl_import(r_exp.text)
    assert revalidated.can_import is True
    assert revalidated.valid_count == 2

    # 4. Replay against two supported strategies (offline mock)
    r_rep = client.post(
        "/api/workloads/replays",
        json={"collection_id": col_id, "candidate_modes": ["adaptive", "fixed_large"]},
    )
    assert r_rep.status_code == 201
    rep = r_rep.json()
    assert rep["execution_kind"] == "simulated_mock"
    assert rep["provider_mode"] == "mock"
    assert rep["collection_hash"] == col["content_sha256"]
    assert rep["candidate_modes"] == ["adaptive", "fixed_large"]
    assert len(rep["candidate_summaries"]) == 2
    assert len(rep["outcomes"]) == 4  # 2 workloads * 2 candidates

    # Verify reproducibility metadata and honest ungraded handling
    assert rep["reproducibility"]["collection_hash"] == col["content_sha256"]
    ungraded_outcomes = [o for o in rep["outcomes"] if o["workload_id"] == "custom-2"]
    assert all(o["grade"] is None for o in ungraded_outcomes)

    # 5. Revisit persisted replay run via GET list & detail
    r_list = client.get("/api/workloads/replays")
    assert r_list.status_code == 200
    assert any(item["replay_id"] == rep["replay_id"] for item in r_list.json()["replays"])

    r_detail = client.get(f"/api/workloads/replays/{rep['replay_id']}")
    assert r_detail.status_code == 200
    assert r_detail.json()["replay_id"] == rep["replay_id"]
    assert len(r_detail.json()["outcomes"]) == 4


@pytest.mark.asyncio
async def test_replay_supplies_identical_inputs_and_records_failures_without_dropping(
    tmp_path: Path,
) -> None:
    """Verify identical workload inputs per candidate and visible failed-workload handling."""
    cfg = load_config()
    cfg.provider_mode = "mock"
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    store = RunStore(tmp_path / "fail_replay.db")

    records = build_sample_workload_records()[:2]
    collection = WorkloadCollectionDetail(
        collection_id="col-fail-test",
        name="Failure Test Collection",
        description="",
        record_count=len(records),
        content_sha256=compute_collection_hash(records),
        is_sample=False,
        categories={"general_faq": 1, "numeric_reasoning": 1},
        metadata={},
        created_at="2026-11-30T00:00:00+00:00",
        updated_at="2026-11-30T00:00:00+00:00",
        records=records,
    )

    seen_inputs: dict[str, list[str]] = {"adaptive": [], "fixed_small": []}

    from neuroroute.baselines.fixed import run_fixed_pipeline

    async def fake_executor(req: QueryRequest) -> QueryResponse:
        seen_inputs[req.mode].append(req.query)
        if req.mode == "fixed_small" and "18 * 14" in req.query:
            raise NeuroRouteError(ErrorCode.PAID_PROVIDER_BLOCKED, "Simulated provider block")
        return await run_fixed_pipeline(
            QueryRequest(query=req.query, mode="fixed_small"),
            cfg,
            reg,
            ret,
            store=None,
        )

    service = WorkloadReplayService(cfg, reg, ret, store, executor_override=fake_executor)
    detail = await service.replay_collection(collection, ["adaptive", "fixed_small"])

    # Exact same workload inputs supplied to both candidates
    assert seen_inputs["adaptive"] == seen_inputs["fixed_small"]
    assert detail.status == "completed_with_errors"
    assert len(detail.outcomes) == 4

    by_mode: dict[str, Any] = {s.candidate_mode: s for s in detail.candidate_summaries}
    assert by_mode["adaptive"].succeeded == 2
    assert by_mode["adaptive"].failed == 0
    assert by_mode["fixed_small"].succeeded == 1
    assert by_mode["fixed_small"].failed == 1

    failed_items = [o for o in detail.outcomes if o.status == "failed"]
    assert len(failed_items) == 1
    assert failed_items[0].error_code == ErrorCode.PAID_PROVIDER_BLOCKED.value
    assert "Simulated provider block" in (failed_items[0].error_message or "")

"""FastAPI router for Workload Lab collections and replay runs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Response

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore
from neuroroute.workloads.replay import WorkloadReplayService
from neuroroute.workloads.schemas import (
    ReplayRequest,
    ReplayRunDetail,
    ReplayRunSummary,
    WorkloadCollectionCreateRequest,
    WorkloadCollectionDetail,
    WorkloadCollectionSummary,
    WorkloadImportPreviewRequest,
    WorkloadImportPreviewResponse,
    WorkloadRecord,
)
from neuroroute.workloads.validation import (
    PRIVACY_NOTICE,
    build_sample_workload_records,
    compute_collection_hash,
    serialize_records_to_jsonl,
    validate_jsonl_import,
)

SAMPLE_COLLECTION_ID = "sample-support-triage-v1"


def _count_categories(records: list[WorkloadRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec.category] = counts.get(rec.category, 0) + 1
    return counts


def _ensure_sample_collection(store: RunStore) -> WorkloadCollectionDetail:
    existing = store.get_workload_collection(SAMPLE_COLLECTION_ID)
    if existing is not None:
        return WorkloadCollectionDetail.model_validate(existing)
    records = build_sample_workload_records()
    now_iso = datetime.now(UTC).isoformat()
    detail = WorkloadCollectionDetail(
        collection_id=SAMPLE_COLLECTION_ID,
        name="Built-in Sample Workloads",
        description=(
            "6 sanitized sample workloads covering FAQ, numeric reasoning, enterprise policy, "
            "high-risk safety abstention, system design, and multi-turn triage."
        ),
        record_count=len(records),
        content_sha256=compute_collection_hash(records),
        is_sample=True,
        categories=_count_categories(records),
        metadata={"built_in": True, "format": "neuroroute-workload-jsonl-v1"},
        created_at=now_iso,
        updated_at=now_iso,
        records=records,
    )
    store.save_workload_collection(detail.model_dump(mode="json"))
    return detail


def build_workloads_router(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    store: RunStore,
) -> APIRouter:
    """Create the /api/workloads router wired to the app's existing services."""
    router = APIRouter(prefix="/api/workloads", tags=["workloads"])
    replay_service = WorkloadReplayService(config, registry, retriever, store)

    @router.get("/collections")
    async def list_collections() -> dict[str, Any]:
        items = store.list_workload_collections()
        return {
            "collections": [
                WorkloadCollectionSummary.model_validate(i).model_dump() for i in items
            ],
            "privacy_notice": PRIVACY_NOTICE,
        }

    @router.post("/collections/preview", response_model=WorkloadImportPreviewResponse)
    async def preview_import(req: WorkloadImportPreviewRequest) -> WorkloadImportPreviewResponse:
        return validate_jsonl_import(req.jsonl_text)

    @router.post("/collections", response_model=WorkloadCollectionDetail, status_code=201)
    async def create_collection(
        req: WorkloadCollectionCreateRequest,
    ) -> WorkloadCollectionDetail:
        preview = validate_jsonl_import(req.jsonl_text)
        if not preview.can_import:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Workload import failed validation.",
                    "issues": [issue.model_dump() for issue in preview.issues],
                },
            )
        now_iso = datetime.now(UTC).isoformat()
        detail = WorkloadCollectionDetail(
            collection_id=f"col_{uuid.uuid4().hex[:12]}",
            name=req.name.strip(),
            description=req.description.strip(),
            record_count=len(preview.valid_records),
            content_sha256=preview.content_sha256 or compute_collection_hash(preview.valid_records),
            is_sample=False,
            categories=_count_categories(preview.valid_records),
            metadata={**req.metadata, "format": "neuroroute-workload-jsonl-v1"},
            created_at=now_iso,
            updated_at=now_iso,
            records=preview.valid_records,
        )
        store.save_workload_collection(detail.model_dump(mode="json"))
        return detail

    @router.post("/collections/sample", response_model=WorkloadCollectionDetail)
    async def seed_sample_collection() -> WorkloadCollectionDetail:
        return _ensure_sample_collection(store)

    @router.get("/collections/{collection_id}", response_model=WorkloadCollectionDetail)
    async def get_collection(collection_id: str) -> WorkloadCollectionDetail:
        raw = store.get_workload_collection(collection_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Workload collection not found.")
        return WorkloadCollectionDetail.model_validate(raw)

    @router.get("/collections/{collection_id}/export")
    async def export_collection(collection_id: str) -> Response:
        raw = store.get_workload_collection(collection_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Workload collection not found.")
        detail = WorkloadCollectionDetail.model_validate(raw)
        jsonl_body = serialize_records_to_jsonl(detail.records)
        filename = f"{detail.collection_id}.jsonl"
        return Response(
            content=jsonl_body,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.delete("/collections/{collection_id}")
    async def delete_collection(collection_id: str) -> dict[str, Any]:
        deleted = store.delete_workload_collection(collection_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Workload collection not found.")
        return {"deleted": True, "collection_id": collection_id}

    @router.post("/replays", response_model=ReplayRunDetail, status_code=201)
    async def run_replay(req: ReplayRequest) -> ReplayRunDetail:
        raw = store.get_workload_collection(req.collection_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Workload collection not found.")
        collection = WorkloadCollectionDetail.model_validate(raw)
        return await replay_service.replay_collection(collection, req.candidate_modes)

    @router.get("/replays")
    async def list_replays(limit: int = 50) -> dict[str, Any]:
        items = store.list_replay_runs(limit=limit)
        return {
            "replays": [ReplayRunSummary.model_validate(i).model_dump() for i in items],
        }

    @router.get("/replays/{replay_id}", response_model=ReplayRunDetail)
    async def get_replay(replay_id: str) -> ReplayRunDetail:
        raw = store.get_replay_run(replay_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Replay run not found.")
        return ReplayRunDetail.model_validate(raw)

    return router

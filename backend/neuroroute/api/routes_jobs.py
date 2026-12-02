"""FastAPI endpoints for Sprint 5 durable asynchronous evaluation jobs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import ValidationError

from neuroroute.jobs.schemas import EvaluationJobSubmitRequest, JobCancelRequest
from neuroroute.jobs.worker import EvaluationJobManager

router = APIRouter(tags=["evaluation-jobs"])


def _manager(request: Request) -> EvaluationJobManager:
    return request.app.state.job_manager


@router.post("/api/jobs/evaluations", status_code=status.HTTP_202_ACCEPTED)
async def submit_evaluation_job(
    request: Request, body: EvaluationJobSubmitRequest
) -> dict[str, Any]:
    """Validate and submit a durable offline mock evaluation job (returns HTTP 202 Accepted)."""
    try:
        job = _manager(request).submit_job(body, auto_schedule=True)
        return job.model_dump(mode="json")
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/jobs")
async def list_jobs(
    request: Request,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    rows = request.app.state.store.list_evaluation_jobs(limit=limit)
    if status_filter:
        rows = [r for r in rows if r.get("status") == status_filter]
    return {"jobs": rows}


@router.get("/api/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    job = request.app.state.store.get_evaluation_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found.")
    return job


@router.get("/api/jobs/{job_id}/events")
async def list_job_events(request: Request, job_id: str) -> dict[str, Any]:
    store = request.app.state.store
    if store.get_evaluation_job(job_id) is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found.")
    return {"events": store.list_evaluation_job_events(job_id)}


@router.post("/api/jobs/{job_id}/cancel")
async def cancel_job(
    request: Request, job_id: str, body: JobCancelRequest | None = None
) -> dict[str, Any]:
    req = body or JobCancelRequest()
    try:
        job = _manager(request).cancel_job(job_id, req)
        return job.model_dump(mode="json")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/retry")
async def retry_job(request: Request, job_id: str) -> dict[str, Any]:
    """Explicitly re-queue an interrupted job for execution."""
    try:
        job = _manager(request).retry_job(job_id)
        return job.model_dump(mode="json")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

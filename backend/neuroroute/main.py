"""FastAPI application for NeuroRoute (Phase 1 + Phase 2: adaptive, SSE, compare, demo)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from neuroroute.api.routes_demo import run_forced_escalation_demo
from neuroroute.api.routes_jobs import router as jobs_router
from neuroroute.api.routes_policies import build_policies_router
from neuroroute.api.routes_rollouts import build_rollouts_router
from neuroroute.api.routes_workloads import build_workloads_router
from neuroroute.api.sse import stream_from_queue
from neuroroute.api.validation import validate_query_request
from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.baselines.static_rules import run_static_rules
from neuroroute.components.registry import list_components
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig, load_config
from neuroroute.core.schemas import (
    NeuroRouteError,
    PublicMode,
    QueryRequest,
    QueryResponse,
)
from neuroroute.jobs.worker import EvaluationJobManager
from neuroroute.providers.registry import ProviderRegistry, runtime_spend_ledger_path
from neuroroute.router.policy import run_adaptive
from neuroroute.storage.db import RunStore


class CompareRequest(BaseModel):
    """Compare adaptive mode against one chosen baseline concurrently."""

    query: str
    baseline: PublicMode = "fixed_max"
    image_b64: str | None = None
    audio_b64: str | None = None


class DemoRequest(BaseModel):
    """Optional stream flag for forced_escalation demo (no confidence override, 12Q)."""

    stream: bool = False


def _is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _check_admin_access(request: Request, x_admin_token: str | None, config: AppConfig) -> None:
    """Enforce Section 7 / 12X admin protection."""
    if config.admin_token:
        if x_admin_token != config.admin_token:
            raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Token.")
        return
    if config.env == "dev" and _is_loopback(request):
        return
    raise HTTPException(
        status_code=403,
        detail="Admin endpoint forbidden outside dev loopback without NEUROROUTE_ADMIN_TOKEN.",
    )


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and wire the FastAPI application."""
    cfg = config or load_config()
    registry = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    retriever = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    db_override = getattr(cfg, "sqlite_path", None)
    default_db = cfg.project_root / "backend" / "data" / "neuroroute.db"
    db_path = Path(db_override) if db_override else default_db
    store = RunStore(db_path)
    job_manager = EvaluationJobManager(cfg, registry, retriever, store)
    job_manager.recover_interrupted_jobs()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        job_manager.recover_interrupted_jobs()
        await job_manager.start_worker()
        try:
            yield
        finally:
            await job_manager.stop_worker()

    app = FastAPI(title="NeuroRoute", version="0.2.0", lifespan=lifespan)
    app.state.config = cfg
    app.state.registry = registry
    app.state.retriever = retriever
    app.state.store = store
    app.state.job_manager = job_manager
    app.include_router(build_workloads_router(cfg, registry, retriever, store))
    app.include_router(build_policies_router(cfg, registry, retriever, store))
    app.include_router(build_rollouts_router(cfg, registry, retriever, store))
    app.include_router(jobs_router)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(NeuroRouteError)
    async def neuroroute_error_handler(_request: Request, exc: NeuroRouteError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code.value, "message": exc.message},
        )

    async def _dispatch_query(
        req: QueryRequest,
        event_queue: asyncio.Queue[dict[str, Any]] | None = None,
    ) -> QueryResponse:
        if req.mode == "adaptive":
            return await run_adaptive(
                req, cfg, registry, retriever, store=store, event_queue=event_queue
            )
        if req.mode == "static_rules":
            return await run_static_rules(
                req, cfg, registry, retriever, store=store, event_queue=event_queue
            )
        return await run_fixed_pipeline(
            req, cfg, registry, retriever, store=store, event_queue=event_queue
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        info = await registry.health_models(query_live=False)
        info["demo_enabled"] = bool(cfg.debug and cfg.env == "dev")
        return info

    @app.get("/api/components")
    async def components() -> dict[str, Any]:
        return {"components": list_components(cfg, registry)}

    @app.post("/api/query", response_model=QueryResponse)
    async def query_endpoint(req: QueryRequest) -> QueryResponse:
        validate_query_request(req, cfg)
        return await _dispatch_query(req)

    def _stream_sse_response(coro_factory: Any) -> StreamingResponse:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=256)

        async def producer() -> None:
            try:
                await coro_factory(queue)
            except asyncio.CancelledError:
                raise
            except NeuroRouteError as exc:
                await queue.put(
                    {"event": "error", "data": {"code": exc.code.value, "message": exc.message}}
                )
            except Exception as exc:
                await queue.put(
                    {
                        "event": "error",
                        "data": {"code": "internal", "message": str(exc) or type(exc).__name__},
                    }
                )
            finally:
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass

        task = asyncio.create_task(producer())
        return StreamingResponse(
            stream_from_queue(queue, producer_task=task),
            media_type="text/event-stream",
        )

    @app.post("/api/query/stream")
    async def query_stream_endpoint(req: QueryRequest) -> StreamingResponse:
        validate_query_request(req, cfg)
        return _stream_sse_response(
            lambda q: _dispatch_query(req, event_queue=q)
        )

    @app.post("/api/compare")
    async def compare_endpoint(req: CompareRequest) -> dict[str, Any]:
        adaptive_req = QueryRequest(
            query=req.query,
            mode="adaptive",
            image_b64=req.image_b64,
            audio_b64=req.audio_b64,
        )
        baseline_req = QueryRequest(
            query=req.query,
            mode=req.baseline,
            image_b64=req.image_b64,
            audio_b64=req.audio_b64,
        )
        validate_query_request(adaptive_req, cfg)
        adaptive_res, baseline_res = await asyncio.gather(
            _dispatch_query(adaptive_req),
            _dispatch_query(baseline_req),
        )
        return {
            "adaptive": adaptive_res.model_dump(),
            "baseline": baseline_res.model_dump(),
            "baseline_mode": req.baseline,
        }

    @app.post("/api/demo/forced_escalation")
    async def demo_forced_escalation(
        request: Request,
        body: DemoRequest | None = None,
    ) -> Any:
        """Dev-only deterministic forced-escalation demo (12Q)."""
        if not (cfg.debug and cfg.env == "dev" and _is_loopback(request)):
            raise HTTPException(
                status_code=403,
                detail=(
                    "forced_escalation demo requires NEUROROUTE_DEBUG=1, "
                    "NEUROROUTE_ENV=dev, and loopback."
                ),
            )
        want_stream = bool(body.stream) if body is not None else False
        if not want_stream:
            return await run_forced_escalation_demo(cfg, retriever, store=store)

        return _stream_sse_response(
            lambda q: run_forced_escalation_demo(
                cfg,
                retriever,
                store=store,
                event_queue=q,
            )
        )

    @app.get("/api/runs")
    async def get_runs(limit: int = 50) -> dict[str, Any]:
        return {"runs": store.list_runs(limit=limit)}

    @app.get("/api/runs/{request_id}")
    async def get_run(request_id: str) -> dict[str, Any]:
        run = store.get_run(request_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return run

    @app.get("/api/eval/results")
    async def eval_results() -> dict[str, Any]:
        """Read-only endpoint serving results/summary.json + replay artifact for Evaluation UI."""
        import json

        summary_path = cfg.project_root / "results" / "summary.json"
        if not summary_path.exists():
            raise HTTPException(status_code=404, detail="Evaluation summary not found.")
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if data.get("split") == "test":
            raise HTTPException(status_code=403, detail="Test-split metrics are not exposed.")
        replay_path = cfg.project_root / "results" / "forced_escalation_replay.json"
        if replay_path.exists():
            data["forced_escalation_replay"] = json.loads(replay_path.read_text(encoding="utf-8"))
        return data

    @app.get("/api/eval/charts/{filename:path}")
    async def eval_chart(filename: str) -> Any:
        """Serve generated evaluation PNG chart safely; rejects traversal and non-PNGs."""

        from fastapi.responses import FileResponse

        if (
            ".." in filename
            or "/" in filename
            or "\\" in filename
            or filename.startswith(".")
            or not filename.endswith(".png")
        ):
            raise HTTPException(status_code=400, detail="Invalid chart filename.")
        charts_dir = (cfg.project_root / "results" / "charts").resolve()
        chart_path = (charts_dir / filename).resolve()
        if chart_path.parent != charts_dir:
            raise HTTPException(status_code=400, detail="Path traversal rejected.")
        if not chart_path.exists():
            raise HTTPException(status_code=404, detail="Chart not found.")
        return FileResponse(chart_path, media_type="image/png")

    @app.post("/api/eval/run")
    async def eval_run_stub(
        request: Request,
        payload: dict[str, Any] | None = None,
        x_admin_token: str | None = Header(default=None),
    ) -> JSONResponse:
        """Guarded stub: rejects final/test runs even with valid admin token (12AR)."""
        _check_admin_access(request, x_admin_token, cfg)
        body = payload or {}
        split = str(body.get("split", "")).strip().lower()
        is_final = bool(body.get("final", False)) or bool(body.get("resume_final", False))
        if split == "test" or is_final:
            return JSONResponse(
                status_code=403,
                content={
                    "code": "final_test_forbidden",
                    "message": (
                        "Final LIVE test evaluations cannot be started or resumed via the API. "
                        "Use the CLI after passing eval preflight."
                    ),
                },
            )
        return JSONResponse(
            status_code=501,
            content={"message": "not implemented until Phase 3"},
        )

    return app


app = create_app()

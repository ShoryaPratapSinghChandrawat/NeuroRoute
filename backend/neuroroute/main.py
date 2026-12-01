"""FastAPI application skeleton for NeuroRoute Phase 1 (Section 7, 11, 12AR)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from neuroroute.api.validation import validate_query_request
from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.components.registry import list_components
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig, load_config
from neuroroute.core.schemas import NeuroRouteError, QueryRequest, QueryResponse
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore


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
    registry = ProviderRegistry(cfg)
    retriever = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    store = RunStore(cfg.project_root / "backend" / "data" / "neuroroute.db")

    app = FastAPI(title="NeuroRoute", version="0.1.0")
    app.state.config = cfg
    app.state.registry = registry
    app.state.retriever = retriever
    app.state.store = store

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
        if req.mode in ("adaptive", "static_rules"):
            raise HTTPException(
                status_code=501,
                detail=f"Mode '{req.mode}' is not implemented in Phase 1.",
            )
        return await run_fixed_pipeline(
            req,
            cfg,
            registry,
            retriever,
            store=store,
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

    @app.post("/api/eval/run")
    async def eval_run_stub(
        request: Request,
        payload: dict[str, Any] | None = None,
        x_admin_token: str | None = Header(default=None),
    ) -> JSONResponse:
        """Guarded Phase 1 stub: rejects final/test runs even with valid admin token (12AR)."""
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

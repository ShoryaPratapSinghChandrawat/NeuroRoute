"""API smoke tests, telemetry contract checks, input limits, and /api/eval/run guard."""

from __future__ import annotations

import base64
import io

import httpx
import pytest
from neuroroute.core.config import load_config
from neuroroute.main import create_app
from PIL import Image


@pytest.fixture
def app_with_token():
    cfg = load_config()
    cfg.admin_token = "secret-test-token"
    return create_app(cfg)


@pytest.mark.asyncio
async def test_api_smoke_health_components_query_runs(app_with_token) -> None:
    transport = httpx.ASGITransport(app=app_with_token)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert "providers" in h
        assert "mock_active" in h
        assert "demo_enabled" in h

        r_comp = await client.get("/api/components")
        assert r_comp.status_code == 200
        assert len(r_comp.json()["components"]) >= 5

        r_q = await client.post(
            "/api/query",
            json={
                "query": "What is the refund window for the Zentara Pro plan?",
                "mode": "fixed_max",
            },
        )
        assert r_q.status_code == 200
        body = r_q.json()

        # Verify required telemetry fields on totals and trace
        totals = body["totals"]
        for field in (
            "relative_cost_units",
            "actual_provider_cost",
            "avoided_cost_units",
            "request_wall_clock_ms",
            "attempt_critical_path_latency_ms",
            "accumulated_attempt_latency_ms",
            "sum_node_wall_clock_ms",
            "tokens_in",
            "tokens_out",
            "n_model_calls",
            "cache_hits",
            "provider_usage",
        ):
            assert field in totals

        req_id = body["request_id"]
        r_run = await client.get(f"/api/runs/{req_id}")
        assert r_run.status_code == 200
        assert r_run.json()["request_id"] == req_id


@pytest.mark.asyncio
async def test_eval_run_rejects_final_test_even_with_valid_admin_token(app_with_token) -> None:
    transport = httpx.ASGITransport(app=app_with_token)
    headers = {"X-Admin-Token": "secret-test-token"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Missing token -> 403
        r_no_tok = await client.post("/api/eval/run", json={"split": "val"})
        assert r_no_tok.status_code == 403

        # Valid token, split=test -> 403
        r_test = await client.post("/api/eval/run", json={"split": "test"}, headers=headers)
        assert r_test.status_code == 403
        assert r_test.json()["code"] == "final_test_forbidden"

        # Valid token, final=true -> 403
        r_final = await client.post("/api/eval/run", json={"final": True}, headers=headers)
        assert r_final.status_code == 403

        # Valid token, non-final -> 501 stub
        r_val = await client.post("/api/eval/run", json={"split": "val"}, headers=headers)
        assert r_val.status_code == 501


@pytest.mark.asyncio
async def test_api_input_limits(app_with_token) -> None:
    transport = httpx.ASGITransport(app=app_with_token)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Oversize text
        r_big = await client.post(
            "/api/query",
            json={"query": "a" * 9000, "mode": "fixed_small"},
        )
        assert r_big.status_code == 413
        assert r_big.json()["code"] == "oversize"

        # Invalid base64
        r_b64 = await client.post(
            "/api/query",
            json={"query": "Describe", "image_b64": "!!!not-base64!!!", "mode": "fixed_small"},
        )
        assert r_b64.status_code == 400
        assert r_b64.json()["code"] == "invalid_media"

        # Spoofed format (plain text bytes encoded as base64)
        spoof = base64.b64encode(b"this is not a real png image").decode("ascii")
        r_spoof = await client.post(
            "/api/query",
            json={"query": "Describe", "image_b64": spoof, "mode": "fixed_small"},
        )
        assert r_spoof.status_code == 400
        assert r_spoof.json()["code"] == "invalid_media"

        # Oversize image side (> 4096 px)
        buf = io.BytesIO()
        Image.new("RGB", (5000, 10), color="red").save(buf, format="PNG")
        big_side = base64.b64encode(buf.getvalue()).decode("ascii")
        r_side = await client.post(
            "/api/query",
            json={"query": "Describe", "image_b64": big_side, "mode": "fixed_small"},
        )
        assert r_side.status_code == 400
        assert r_side.json()["code"] == "invalid_media"


@pytest.mark.asyncio
async def test_decompression_bomb_and_invalid_base64(app_with_token) -> None:
    transport = httpx.ASGITransport(app=app_with_token)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 4000x4000 solid-color PNG compresses to ~25 KB (well under 5 MB byte limit)
        # and sides <= 4096, but decoded pixels = 16,000,000 > max_image_pixels (12,000,000)
        buf = io.BytesIO()
        Image.new("1", (4000, 4000), color=0).save(buf, format="PNG", compress_level=9)
        bomb_bytes = buf.getvalue()
        assert len(bomb_bytes) < 50_000
        bomb_b64 = base64.b64encode(bomb_bytes).decode("ascii")

        r_bomb = await client.post(
            "/api/query",
            json={"query": "Describe", "image_b64": bomb_b64, "mode": "fixed_small"},
        )
        assert r_bomb.status_code in (400, 413)
        body = r_bomb.json()
        assert body["code"] in ("invalid_media", "image_too_large")
        assert "Traceback" not in r_bomb.text

        # Invalid base64 -> invalid_media with clean JSON
        r_bad_b64 = await client.post(
            "/api/query",
            json={
                "query": "Describe",
                "image_b64": "@@@not_valid_base64@@@",
                "mode": "fixed_small",
            },
        )
        assert r_bad_b64.status_code == 400
        assert r_bad_b64.json()["code"] == "invalid_media"
        assert "Traceback" not in r_bad_b64.text


@pytest.mark.asyncio
async def test_eval_results_and_charts_security(app_with_token) -> None:
    """Verify /api/eval/results hygiene & /api/eval/charts path-traversal rejection."""
    transport = httpx.ASGITransport(app=app_with_token)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. /api/eval/results returns val-only summary with no gold answers and SKIPPED from file
        r_res = await client.get("/api/eval/results")
        assert r_res.status_code == 200
        data = r_res.json()
        assert data["split"] == "val"
        assert data["split"] != "test"
        raw_text = r_res.text.lower()
        assert '"gold"' not in raw_text
        assert data["adaptive_tuned"]["status"] == "SKIPPED"
        assert data["adaptive_trained"]["status"] == "SKIPPED"
        assert data["adaptive_tuned"].get("reason")
        assert data["adaptive_trained"].get("reason")

        # 2. Path traversal, encoded traversal, absolute path, and non-png rejected
        for bad in (
            "../summary.json",
            "%2e%2e/summary.json",
            "%2e%2e%2fsummary.json",
            "/etc/passwd",
            "01_pareto_cost_vs_accuracy.jpg",
            "summary.json",
        ):
            r_bad = await client.get(f"/api/eval/charts/{bad}")
            assert r_bad.status_code in (
                400,
                404,
            ), f"Expected 400/404 for {bad}, got {r_bad.status_code}"

        # 3. Unknown .png -> 404
        r_unk = await client.get("/api/eval/charts/nonexistent_chart_999.png")
        assert r_unk.status_code == 404

        # 4. Valid .png -> 200 image/png
        r_ok = await client.get("/api/eval/charts/01_pareto_cost_vs_accuracy.png")
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"].startswith("image/png")


@pytest.mark.asyncio
async def test_sse_stream_all_public_modes_and_full_finished_payload(app_with_token) -> None:
    """Verify fixed/static/adaptive SSE streams emit plan_created, node_finished, and finished."""
    import json

    transport = httpx.ASGITransport(app=app_with_token)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for mode in ("fixed_small", "fixed_max", "static_rules", "adaptive"):
            r = await client.post(
                "/api/query/stream",
                json={"query": "What is the refund window for the Zentara Pro plan?", "mode": mode},
            )
            assert r.status_code == 200
            frames = [blk.strip() for blk in r.text.split("\n\n") if blk.strip()]
            events = []
            for blk in frames:
                ev = ""
                data = {}
                for ln in blk.splitlines():
                    if ln.startswith("event:"):
                        ev = ln.split(":", 1)[1].strip()
                    elif ln.startswith("data:"):
                        data = json.loads(ln.split(":", 1)[1].strip())
                events.append((ev, data))
            names = [e[0] for e in events]
            assert names[0] == "plan_created", f"{mode}: {names}"
            assert "node_finished" in names, f"{mode}: {names}"
            assert names[-1] == "finished", f"{mode}: {names}"
            fin = events[-1][1]
            assert "trace" in fin and len(fin["trace"]) >= 1
            assert "confidence_report" in fin
            assert "abstention_reason" in fin
            assert "escalations" in fin

        # Attached chart without image_b64 -> missing_input (12U)
        r_chart = await client.post(
            "/api/query",
            json={"query": "Summarize the attached chart.", "mode": "adaptive"},
        )
        assert r_chart.status_code == 400
        assert r_chart.json()["code"] == "missing_input"


@pytest.mark.asyncio
async def test_sse_stream_from_queue_cancels_producer_on_disconnect() -> None:
    """NR-CODEX-006: client disconnect cancels background SSE producer task."""
    import asyncio

    from neuroroute.api.sse import stream_from_queue

    q: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=4)
    cancelled = asyncio.Event()

    async def slow_producer() -> None:
        try:
            await q.put({"event": "plan_created", "data": {"plan_id": "p1"}})
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(slow_producer())
    gen = stream_from_queue(q, producer_task=task)
    first = await anext(gen)
    assert "plan_created" in first
    await gen.aclose()
    assert cancelled.is_set() is True
    assert task.done() is True

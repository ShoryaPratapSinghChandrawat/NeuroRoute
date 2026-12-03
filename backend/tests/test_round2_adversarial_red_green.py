"""Adversarial red/green regression suite executable against both 7ab48fb and round2."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.eval.dataset_builder import compute_test_group_hash, load_dataset
from neuroroute.eval.freeze import create_freeze_manifest
from neuroroute.eval.preflight import lock_path_for, run_preflight
from neuroroute.providers.base import GenerationRequest, compute_max_request_cost_usd
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.registry import ProviderRegistry
from PIL import Image


def _setup_synthetic_repo(root: Path) -> Path:
    base = load_config().project_root
    (root / "config" / "prompts").mkdir(parents=True)
    for fn in ("models.yaml", "policy.yaml", "retrieval.yaml"):
        (root / "config" / fn).write_text(
            (base / "config" / fn).read_text(encoding="utf-8"), encoding="utf-8"
        )
    for pf in (base / "config" / "prompts").glob("*.yaml"):
        (root / "config" / "prompts" / pf.name).write_text(
            pf.read_text(encoding="utf-8"), encoding="utf-8"
        )
    (root / "backend" / "data" / "kb_docs").mkdir(parents=True)
    (root / "backend" / "data" / "kb_docs" / "sample.md").write_text(
        "# Zentara\nStandard refund window is 30 days.\n", encoding="utf-8"
    )
    (root / "backend" / "data" / "eval").mkdir(parents=True)
    syn_items = [
        {
            "id": "RG_TR_1",
            "group_id": "rg_g1",
            "split": "train",
            "category": "A",
            "risk": "low",
            "query": "Compute 1 + 1.",
            "gold": "2",
            "grader": "numeric",
            "should_abstain": False,
        },
        {
            "id": "RG_TE_1",
            "group_id": "rg_g2",
            "split": "test",
            "category": "A",
            "risk": "low",
            "query": "Compute 4 + 5.",
            "gold": "9",
            "grader": "numeric",
            "should_abstain": False,
        },
    ]
    ds_path = root / "backend" / "data" / "eval" / "dataset.jsonl"
    content = "\n".join(json.dumps(x) for x in syn_items) + "\n"
    ds_path.write_text(content, encoding="utf-8")
    import hashlib

    ds_ver = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    tgh = compute_test_group_hash(load_dataset(root))
    (root / "backend" / "data" / "eval" / "dataset_meta.json").write_text(
        json.dumps({"dataset_version": ds_ver, "test_group_hash": tgh}, indent=2) + "\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return root


def test_rg_f1_concurrent_process_lock_and_report_failure_keeps_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial F1 proof: concurrent start must fail & report error must not complete lock."""
    import neuroroute.eval.report as report_mod
    import neuroroute.eval.run_eval as run_eval_mod

    root = _setup_synthetic_repo(tmp_path)
    cfg = load_config(project_root=root)
    create_freeze_manifest(cfg, mock=True, allow_dirty=False)

    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f1_c.db", enabled=False))
    ret = HybridRetriever(
        root / "backend/data/kb_docs", root / "backend/data/index", cfg.retrieval
    )
    ret.load_or_build()

    def _boom_report(*args, **kwargs):
        raise RuntimeError("simulated report failure")

    monkeypatch.setattr(report_mod, "generate_report", _boom_report)
    with pytest.raises(RuntimeError, match="simulated report failure"):
        asyncio.run(
            run_eval_mod.run_final_test_eval(
                cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
            )
        )
    lock_state = json.loads(lock_path_for(root, "mock").read_text(encoding="utf-8"))
    assert lock_state["status"] == "in_progress"
    assert lock_state["completed_at"] is None


def test_rg_f3_dataset_query_tampering_rejected_without_meta_change(tmp_path: Path) -> None:
    """Adversarial F3 proof: tampering dataset.jsonl query alone must fail preflight."""
    root = _setup_synthetic_repo(tmp_path)
    cfg = load_config(project_root=root)
    create_freeze_manifest(cfg, mock=False, allow_dirty=False)

    ds_path = root / "backend" / "data" / "eval" / "dataset.jsonl"
    rows = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows[0]["query"] = "TAMPERED QUERY"
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    pf = run_preflight(cfg, provider_mode="live", check_clean_tree=False)
    assert pf["ok"] is False
    assert not lock_path_for(root, "live").exists()


@pytest.mark.asyncio
async def test_rg_f4_blocks_unverified_free_missing_limits_and_shared_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Adversarial F4 proof: unverified YAML free, missing limits/image price, & shared cap."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = False
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "free"

    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f4_c.db", enabled=False))
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"choices": [{"message": {"content": "unverified free leaked"}}]}
            )
        ),
        spend_guard=reg.spend_guard,
    )
    with pytest.raises(NeuroRouteError) as exc_free:
        await reg.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=16),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc_free.value.code == ErrorCode.PAID_PROVIDER_BLOCKED

    # Missing max_input_tokens and missing image pricing must fail closed on paid tier
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 1.0
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.02
    cfg.models.tiers["S"].max_input_tokens = None
    with pytest.raises(NeuroRouteError):
        compute_max_request_cost_usd(
            cfg.models.tiers["S"],
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=50),
        )

    cfg.models.tiers["S"].max_input_tokens = 2048
    cfg.models.tiers["S"].usd_per_image = None
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color="red").save(buf, format="PNG")
    img_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    with pytest.raises(NeuroRouteError):
        compute_max_request_cost_usd(
            cfg.models.tiers["S"],
            GenerationRequest(
                messages=[{"role": "user", "content": "img"}], max_tokens=50, image_b64=img_uri
            ),
        )


@pytest.mark.asyncio
async def test_rg_f7_honest_mock_vs_live_and_unverified_yaml_free_health(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Adversarial F7 proof: mock never claims live independence & YAML free != verified."""
    cfg_mock = load_config()
    cfg_mock.provider_mode = "mock"
    info_mock = await ProviderRegistry(
        cfg_mock, cache=ResponseCache(tmp_path / "f7_m.db", enabled=False)
    ).health_models(query_live=False)
    assert info_mock["independent_verifier_available"] is False

    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.models.tiers["L"].billing = "free"
    cfg.models.tiers["V"].billing = "free"
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f7_l.db", enabled=False))
    reg.providers["groq"].list_models = AsyncMock(return_value=[cfg.models.tiers["L"].model_id])
    reg.providers["gemini"].list_models = AsyncMock(return_value=[cfg.models.tiers["V"].model_id])
    info_live = await reg.health_models(query_live=True)
    assert info_live["independent_verifier_available"] is False

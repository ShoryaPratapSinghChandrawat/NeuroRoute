"""Adversarial Red/Green proof suite for Round 3 remediations (F1, F4, F7)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import neuroroute.eval.preflight as pf_mod
import neuroroute.eval.run_eval as run_eval_mod
import pytest
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import ModelTierConfig, load_config
from neuroroute.core.schemas import ErrorCode, NeuroRouteError
from neuroroute.eval.dataset_builder import (
    compute_dataset_version_from_file,
    compute_test_group_hash,
    load_dataset,
)
from neuroroute.eval.freeze import create_freeze_manifest
from neuroroute.providers import base as base_mod
from neuroroute.providers.base import (
    BillingVerificationEvidence,
    GenerationRequest,
    PaidSpendGuard,
    compute_max_request_cost_usd,
    compute_upper_bound_input_tokens,
)
from neuroroute.providers.cache import ResponseCache
from neuroroute.providers.openrouter import OpenRouterProvider
from neuroroute.providers.registry import ProviderRegistry

from tests.test_eval_resume_final import _make_synthetic_final_repo


def _swap_to_v2(root: Path) -> str:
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
        ["git", "add", "backend/data/eval/dataset.jsonl", "backend/data/eval/dataset_meta.json"],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "v2"], cwd=root, check=True)
    cfg = load_config(project_root=root)
    man = create_freeze_manifest(cfg, mock=True, allow_dirty=False)["manifest"]
    return str(man["manifest_hash"])


def _record_valid_pricing_if_supported(
    target: PaidSpendGuard | ProviderRegistry,
    *,
    provider: str,
    model_id: str,
    usd_per_1k_reasoning: float | None = None,
) -> object | None:
    issue_fn = getattr(base_mod, "issue_signed_pricing_attestation", None)
    now = datetime.now(UTC)
    if callable(issue_fn):
        att = issue_fn(
            attestation_id=f"r3_{provider}_{model_id}",
            key_id="r3-test-p",
            secret_key=b"r3-test-pricing-secret",
            provider=provider,
            model_id=model_id,
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            usd_per_1k_reasoning=usd_per_1k_reasoning,
            max_input_tokens=4096,
            source_artifact_id="r3-fixture",
            source_digest_sha256="a" * 64,
            verified_at=now,
            effective_date=now,
            expires_at=now + timedelta(hours=2),
        )
        rec_att = getattr(target, "record_pricing_attestation", None)
        if callable(rec_att):
            rec_att(att)
        return att
    p_cls = getattr(base_mod, "PricingVerificationEvidence", None)
    if p_cls is None:
        return None
    ev = p_cls(
        provider=provider,
        model_id=model_id,
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        usd_per_1k_reasoning=usd_per_1k_reasoning,
        max_input_tokens=4096,
        source="openrouter_pricing_api",
        verified_at=now,
        effective_date=now,
        expires_at=now + timedelta(hours=2),
    )
    rec_fn = getattr(target, "record_pricing_verification", None)
    if callable(rec_fn):
        rec_fn(ev)
    return ev


def test_r3_f1_no_stale_snapshot_against_swapped_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1. Pausing after pre-guard preflight & replacing dataset/manifest cannot eval V1 items."""
    root = _make_synthetic_final_repo(tmp_path)
    monkeypatch.setenv("NEUROROUTE_ROOT", str(root))
    monkeypatch.setenv("NEUROROUTE_PROVIDER_MODE", "mock")
    cfg = load_config(project_root=root)
    create_freeze_manifest(cfg, mock=True, allow_dirty=False)
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(root / "backend/data/kb_docs", root / "backend/data/index", cfg.retrieval)
    ret.load_or_build()

    swapped: dict[str, str] = {}
    orig_enter = pf_mod.ExclusiveProcessGuard.__enter__

    def _swap(self):
        if not swapped:
            swapped["v2"] = _swap_to_v2(root)
        return orig_enter(self)

    monkeypatch.setattr(pf_mod.ExclusiveProcessGuard, "__enter__", _swap)
    res = asyncio.run(
        run_eval_mod.run_final_test_eval(
            cfg, reg, ret, provider_mode="mock", modes=["fixed_small"]
        )
    )
    assert res["status"] == "COMPLETED"
    runs_file = root / "results" / "final_mock" / "runs_fixed_small.mock.jsonl"
    ids = [
        json.loads(ln)["id"]
        for ln in runs_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert ids == ["V2_TE_101", "V2_TE_202"]


@pytest.mark.asyncio
async def test_r3_f4_yaml_only_prices_blocked_without_pricing_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """2. Unverified YAML prices alone must NEVER unlock paid dispatch."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    called = {"n": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.policy.allow_paid_providers = True
    cfg.policy.max_actual_cost_usd = 1.0
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "paid"
    cfg.models.tiers["S"].usd_per_1k_in = 0.01
    cfg.models.tiers["S"].usd_per_1k_out = 0.02
    cfg.models.tiers["S"].max_input_tokens = 4096
    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "c.db", enabled=False),
        spend_ledger_path=tmp_path / "l.db",
    )
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-secret", transport=httpx.MockTransport(handler), spend_guard=reg.spend_guard
    )
    with pytest.raises(NeuroRouteError) as exc:
        await reg.invoke(
            "S",
            GenerationRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=50),
            strict_live=True,
            allow_mock_fallback=False,
        )
    assert exc.value.code == ErrorCode.PAID_PROVIDER_BLOCKED
    assert called["n"] == 0


def test_r3_f4_missing_reasoning_price_never_substitutes_output_rate() -> None:
    """3. Missing usd_per_1k_reasoning must fail closed instead of falling back to output rate."""
    tier = ModelTierConfig(
        provider="openrouter",
        model_id="openai/gpt-oss-120b",
        family="gpt-oss",
        billing="paid",
        usd_per_1k_in=0.01,
        usd_per_1k_out=0.02,
        usd_per_1k_reasoning=None,
        max_input_tokens=4096,
        max_reasoning_tokens=1000,
    )
    p_cls = getattr(base_mod, "PricingVerificationEvidence", None)
    kwargs = {}
    if p_cls is not None:
        now = datetime.now(UTC)
        kwargs["pricing_evidence"] = p_cls(
            provider="openrouter",
            model_id="openai/gpt-oss-120b",
            usd_per_1k_in=0.01,
            usd_per_1k_out=0.02,
            usd_per_1k_reasoning=None,
            max_input_tokens=4096,
            source="openrouter_pricing_api",
            verified_at=now,
            effective_date=now,
            expires_at=now + timedelta(hours=1),
        )
    with pytest.raises(NeuroRouteError) as exc:
        compute_max_request_cost_usd(
            tier,
            GenerationRequest(messages=[{"role": "user", "content": "think"}], max_tokens=50),
            **kwargs,
        )
    assert exc.value.code == ErrorCode.PAID_PROVIDER_BLOCKED


def test_r3_f4_unsupported_request_structure_fails_closed() -> None:
    """4. Unrecognized structured content parts must fail closed instead of generic JSON sizing."""
    with pytest.raises(NeuroRouteError) as exc:
        compute_upper_bound_input_tokens(
            [{"role": "user", "content": [{"type": "audio_input", "data": "abc"}]}],
            model_id="openai/gpt-4o",
        )
    assert exc.value.code == ErrorCode.PAID_PROVIDER_BLOCKED


@pytest.mark.asyncio
async def test_r3_f4_free_tpm_limit_enforced_live_and_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """5. free_tpm_limit must be actively enforced rather than ignored."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.models.tiers["S"].provider = "openrouter"
    cfg.models.tiers["S"].billing = "free"
    reg = ProviderRegistry(
        cfg,
        cache=ResponseCache(tmp_path / "tpm_c.db", enabled=False),
        spend_ledger_path=tmp_path / "tpm_l.db",
    )
    now = datetime.now(UTC)
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider="openrouter",
            model_id=cfg.models.tiers["S"].model_id,
            verified_billing="free",
            source="openrouter_models_api",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
            free_rpm_limit=100,
            free_tpm_limit=800,
        )
    )
    reg.providers["openrouter"] = OpenRouterProvider(
        api_key="or-secret",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "model": "m",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0},
                },
            )
        ),
        spend_guard=reg.spend_guard,
    )
    req = GenerationRequest(
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=500,
        cache_namespace="tpm_ns_1",
    )
    await reg.invoke("S", req, strict_live=True, allow_mock_fallback=False)
    req2 = GenerationRequest(
        messages=[{"role": "user", "content": "hi 2"}],
        max_tokens=500,
        cache_namespace="tpm_ns_2",
    )
    with pytest.raises(NeuroRouteError) as exc:
        await reg.invoke("S", req2, strict_live=True, allow_mock_fallback=False)
    assert exc.value.code == ErrorCode.RATE_LIMITED


def _seed_test_reservation(
    db: Path, res_id: str, provider: str, model_id: str, usd: float
) -> None:
    ts = datetime.now(UTC).isoformat()
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE ledger_state SET reserved_usd = reserved_usd + ? WHERE id = 1", (usd,))
        conn.execute(
            "INSERT INTO reservations (reservation_id, provider, model_id, billing, "
            "reserved_usd, actual_usd, dispatched, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'paid', ?, NULL, 0, 'reserved', ?, ?)",
            (res_id, provider, model_id, usd, ts, ts),
        )
        conn.commit()


@pytest.mark.asyncio
async def test_r3_f4_equal_value_reservations_reconciled_strictly_by_id(tmp_path: Path) -> None:
    """6. Equal-USD reservations must be tracked and settled strictly by exact reservation_id."""
    db = tmp_path / "id.db"
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db,
        pricing_trust_roots={"r3-test-p": b"r3-test-pricing-secret"},
    )
    _record_valid_pricing_if_supported(guard, provider="openrouter", model_id="m")
    res_kwargs = (
        {"token_bound_kind": "exact_provider_count"}
        if hasattr(base_mod, "TokenBoundResult")
        else {}
    )
    with pytest.raises(NeuroRouteError, match="paid_dispatch_not_supported"):
        await guard.check_and_reserve("openrouter", "m", "paid", 0.015, **res_kwargs)

    id1, id2 = "res_r3_eq_1", "res_r3_eq_2"
    _seed_test_reservation(db, id1, "openrouter", "m", 0.015)
    _seed_test_reservation(db, id2, "openrouter", "m", 0.015)

    await guard.mark_dispatched(id2)  # type: ignore[attr-defined]
    await guard.reconcile(id2, 0.005, billing="paid", provider="openrouter", model_id="m")  # type: ignore[arg-type]
    with sqlite3.connect(str(db)) as conn:
        st1 = conn.execute(
            "SELECT status FROM reservations WHERE reservation_id = ?", (id1,)
        ).fetchone()[0]
        st2 = conn.execute(
            "SELECT status FROM reservations WHERE reservation_id = ?", (id2,)
        ).fetchone()[0]
    assert st1 == "reserved"
    assert st2 == "settled"


@pytest.mark.asyncio
async def test_r3_f4_crash_recovery_distinguishes_dispatched_from_reserved(tmp_path: Path) -> None:
    """7. Never-dispatched released cleanly; dispatched crash preserves reserved exposure."""
    db = tmp_path / "crash.db"
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        spend_ledger_path=db,
        pricing_trust_roots={"r3-test-p": b"r3-test-pricing-secret"},
    )
    _record_valid_pricing_if_supported(guard, provider="openrouter", model_id="m")
    undisp_id, disp_id = "res_r3_undisp", "res_r3_disp"
    _seed_test_reservation(db, undisp_id, "openrouter", "m", 0.02)
    _seed_test_reservation(db, disp_id, "openrouter", "m", 0.03)
    mark_fn = getattr(guard, "mark_dispatched", None)
    recover_fn = getattr(guard, "recover_never_dispatched_reservations", None)
    assert callable(mark_fn) and callable(recover_fn)

    await mark_fn(disp_id)  # type: ignore[attr-defined]
    released = await recover_fn()
    assert released == [undisp_id]
    assert guard.reserved_usd == pytest.approx(0.03)


@pytest.mark.asyncio
async def test_r3_f4_no_silent_temp_fallback_for_paid_guard() -> None:
    """8. Paid execution without explicit persistent shared ledger path must fail closed."""
    guard = PaidSpendGuard(
        allow_paid_providers=True,
        max_actual_cost_usd=1.0,
        pricing_trust_roots={"r3-test-p": b"r3-test-pricing-secret"},
    )
    _record_valid_pricing_if_supported(guard, provider="openrouter", model_id="m")
    with pytest.raises(NeuroRouteError) as exc:
        await guard.check_and_reserve("openrouter", "m", "paid", 0.01)
    assert exc.value.code == ErrorCode.PAID_PROVIDER_BLOCKED


@pytest.mark.asyncio
async def test_r3_f7_list_models_alone_never_proves_generation_or_verifier_readiness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """9. list_models + billing verification alone keeps generation/verifier readiness False."""
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    cfg = load_config()
    cfg.provider_mode = "auto"
    cfg.models.tiers["L"].billing = "free"
    cfg.models.tiers["V"].billing = "free"
    reg = ProviderRegistry(cfg, cache=ResponseCache(tmp_path / "f7.db", enabled=False))
    l_id = cfg.models.tiers["L"].model_id
    v_id = cfg.models.tiers["V"].model_id
    reg.providers["groq"].list_models = AsyncMock(return_value=[l_id])
    reg.providers["gemini"].list_models = AsyncMock(return_value=[v_id])
    now = datetime.now(UTC)
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider=cfg.models.tiers["L"].provider,
            model_id=l_id,
            verified_billing="free",
            source="groq_account_probe",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    reg.record_billing_verification(
        BillingVerificationEvidence(
            provider=cfg.models.tiers["V"].provider,
            model_id=v_id,
            verified_billing="free",
            source="gemini_billing_audit",
            verified_at=now,
            expires_at=now + timedelta(hours=1),
        )
    )
    info = await reg.health_models(query_live=True, now=now)
    vs = info["verifier_status"]
    assert vs.get("account_model_list_accessible") is True
    assert vs.get("generation_capability_verified") is False
    assert vs["operational_probe_success"] is False
    assert info["independent_verifier_available"] is False

"""FastAPI router for Policy Intelligence: policies, versions, gates, and evaluations."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.policies.benchmark import (
    PolicyBenchmarkCreateRequest,
    PolicyBenchmarkReportRecord,
    PolicyBenchmarkService,
)
from neuroroute.policies.engine import (
    PolicyEvaluationService,
    compute_policy_hash,
    diff_policy_parameters,
)
from neuroroute.policies.schemas import (
    PolicyCloneRequest,
    PolicyCompareRequest,
    PolicyCreateRequest,
    PolicyDefinitionDiff,
    PolicyDetail,
    PolicyEvaluationDetail,
    PolicyEvaluationRequest,
    PolicyEvaluationSummary,
    PolicyParameters,
    PolicySummary,
    PolicyVersionCreateRequest,
    PolicyVersionRecord,
    PromotionGateConfig,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.storage.db import RunStore
from neuroroute.workloads.schemas import WorkloadCollectionDetail

BASELINE_POLICY_ID = "baseline-active"
DEFAULT_GATE_ID = "default-safe-gates"


def _ensure_baseline_policy(config: AppConfig, store: RunStore) -> PolicyDetail:
    existing = store.get_policy(BASELINE_POLICY_ID)
    if existing is not None:
        return PolicyDetail.model_validate(existing)
    params = PolicyParameters.from_policy_config(config.policy)
    now_iso = datetime.now(UTC).isoformat()
    ver = PolicyVersionRecord(
        policy_id=BASELINE_POLICY_ID,
        version=1,
        parent_version=None,
        name="Active Baseline Policy",
        description="Read-only snapshot of the currently active NeuroRoute routing policy.",
        parameters=params,
        content_sha256=compute_policy_hash(params),
        status="active_baseline",
        created_at=now_iso,
    )
    store.save_policy(
        BASELINE_POLICY_ID,
        ver.name,
        ver.description,
        is_baseline=True,
        created_at=now_iso,
        updated_at=now_iso,
    )
    store.save_policy_version(ver.model_dump(mode="json"))
    loaded = store.get_policy(BASELINE_POLICY_ID)
    assert loaded is not None
    return PolicyDetail.model_validate(loaded)


def _ensure_default_gate(store: RunStore) -> PromotionGateConfig:
    existing = store.get_promotion_gate(DEFAULT_GATE_ID)
    if existing is not None:
        return PromotionGateConfig.model_validate(existing)
    default_gate = PromotionGateConfig(
        gate_id=DEFAULT_GATE_ID,
        name="Default Safe Promotion Gates",
    )
    store.save_promotion_gate(default_gate.model_dump(mode="json"), datetime.now(UTC).isoformat())
    return default_gate


def build_policies_router(
    config: AppConfig,
    registry: ProviderRegistry,
    retriever: HybridRetriever,
    store: RunStore,
) -> APIRouter:
    """Create the Policy Intelligence router wired to existing NeuroRoute services."""
    router = APIRouter(tags=["policies"])
    eval_service = PolicyEvaluationService(config, registry, retriever, store)

    @router.get("/api/policies")
    async def list_policies() -> dict[str, Any]:
        _ensure_baseline_policy(config, store)
        items = store.list_policies()
        return {
            "policies": [PolicySummary.model_validate(i).model_dump() for i in items],
        }

    @router.post("/api/policies", response_model=PolicyDetail, status_code=201)
    async def create_policy(req: PolicyCreateRequest) -> PolicyDetail:
        _ensure_baseline_policy(config, store)
        now_iso = datetime.now(UTC).isoformat()
        policy_id = f"pol_{uuid.uuid4().hex[:10]}"
        ver = PolicyVersionRecord(
            policy_id=policy_id,
            version=1,
            parent_version=None,
            name=req.name.strip(),
            description=req.description.strip(),
            parameters=req.parameters,
            content_sha256=compute_policy_hash(req.parameters),
            status="draft",
            created_at=now_iso,
        )
        store.save_policy(
            policy_id,
            ver.name,
            ver.description,
            is_baseline=False,
            created_at=now_iso,
            updated_at=now_iso,
        )
        store.save_policy_version(ver.model_dump(mode="json"))
        loaded = store.get_policy(policy_id)
        assert loaded is not None
        return PolicyDetail.model_validate(loaded)

    @router.get("/api/policies/{policy_id}", response_model=PolicyDetail)
    async def get_policy(policy_id: str) -> PolicyDetail:
        _ensure_baseline_policy(config, store)
        raw = store.get_policy(policy_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Policy not found.")
        return PolicyDetail.model_validate(raw)

    @router.delete("/api/policies/{policy_id}")
    async def delete_policy(policy_id: str) -> dict[str, Any]:
        ok, reason = store.delete_draft_policy(policy_id)
        if not ok:
            if reason == "not_found":
                raise HTTPException(status_code=404, detail="Policy not found.")
            raise HTTPException(status_code=409, detail=f"Policy cannot be deleted ({reason}).")
        return {"deleted": True, "policy_id": policy_id}

    @router.post("/api/policies/{policy_id}/clone", response_model=PolicyDetail, status_code=201)
    async def clone_policy(policy_id: str, req: PolicyCloneRequest) -> PolicyDetail:
        _ensure_baseline_policy(config, store)
        source = store.get_policy(policy_id)
        if source is None:
            raise HTTPException(status_code=404, detail="Source policy not found.")
        src_ver_num = req.source_version or int(source["latest_version"])
        src_ver = store.get_policy_version(policy_id, src_ver_num)
        if src_ver is None:
            raise HTTPException(status_code=404, detail="Source policy version not found.")
        params = PolicyParameters.model_validate(src_ver["parameters"])
        now_iso = datetime.now(UTC).isoformat()
        new_id = f"pol_{uuid.uuid4().hex[:10]}"
        ver = PolicyVersionRecord(
            policy_id=new_id,
            version=1,
            parent_version=None,
            name=req.name.strip(),
            description=req.description.strip() or f"Cloned from {policy_id} v{src_ver_num}",
            parameters=params,
            content_sha256=compute_policy_hash(params),
            status="draft",
            created_at=now_iso,
        )
        store.save_policy(
            new_id,
            ver.name,
            ver.description,
            is_baseline=False,
            created_at=now_iso,
            updated_at=now_iso,
        )
        store.save_policy_version(ver.model_dump(mode="json"))
        loaded = store.get_policy(new_id)
        assert loaded is not None
        return PolicyDetail.model_validate(loaded)

    @router.post(
        "/api/policies/{policy_id}/versions",
        response_model=PolicyVersionRecord,
        status_code=201,
    )
    async def create_policy_version(
        policy_id: str,
        req: PolicyVersionCreateRequest,
    ) -> PolicyVersionRecord:
        _ensure_baseline_policy(config, store)
        existing = store.get_policy(policy_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Policy not found.")
        if existing["is_baseline"]:
            raise HTTPException(
                status_code=403,
                detail="Active baseline policy is immutable. Clone it to create a draft.",
            )
        prev_ver = int(existing["latest_version"])
        next_ver = prev_ver + 1
        now_iso = datetime.now(UTC).isoformat()
        ver = PolicyVersionRecord(
            policy_id=policy_id,
            version=next_ver,
            parent_version=prev_ver,
            name=existing["name"],
            description=req.description.strip() or existing["description"],
            parameters=req.parameters,
            content_sha256=compute_policy_hash(req.parameters),
            status="draft",
            created_at=now_iso,
        )
        store.save_policy_version(ver.model_dump(mode="json"))
        return ver

    @router.get("/api/policies/{policy_id}/versions")
    async def list_policy_versions(policy_id: str) -> dict[str, Any]:
        _ensure_baseline_policy(config, store)
        versions = store.get_policy_versions(policy_id)
        if not versions:
            raise HTTPException(status_code=404, detail="Policy not found.")
        return {
            "policy_id": policy_id,
            "versions": [PolicyVersionRecord.model_validate(v).model_dump() for v in versions],
        }

    @router.get(
        "/api/policies/{policy_id}/versions/{version}",
        response_model=PolicyVersionRecord,
    )
    async def get_policy_version(policy_id: str, version: int) -> PolicyVersionRecord:
        _ensure_baseline_policy(config, store)
        raw = store.get_policy_version(policy_id, version)
        if raw is None:
            raise HTTPException(status_code=404, detail="Policy version not found.")
        return PolicyVersionRecord.model_validate(raw)

    @router.post("/api/policies/compare", response_model=PolicyDefinitionDiff)
    async def compare_policies(req: PolicyCompareRequest) -> PolicyDefinitionDiff:
        _ensure_baseline_policy(config, store)
        b_raw = store.get_policy_version(req.baseline_policy_id, req.baseline_version)
        c_raw = store.get_policy_version(req.candidate_policy_id, req.candidate_version)
        if b_raw is None or c_raw is None:
            raise HTTPException(status_code=404, detail="Baseline or candidate version not found.")
        return diff_policy_parameters(
            PolicyVersionRecord.model_validate(b_raw),
            PolicyVersionRecord.model_validate(c_raw),
        )

    @router.get("/api/promotion-gates")
    async def list_promotion_gates() -> dict[str, Any]:
        _ensure_default_gate(store)
        gates = store.list_promotion_gates()
        return {
            "gates": [PromotionGateConfig.model_validate(g).model_dump() for g in gates],
        }

    @router.post("/api/promotion-gates", response_model=PromotionGateConfig, status_code=201)
    async def save_promotion_gate(req: PromotionGateConfig) -> PromotionGateConfig:
        store.save_promotion_gate(req.model_dump(mode="json"), datetime.now(UTC).isoformat())
        return req

    @router.post("/api/policy-evaluations", response_model=PolicyEvaluationDetail, status_code=201)
    async def run_policy_evaluation(req: PolicyEvaluationRequest) -> PolicyEvaluationDetail:
        _ensure_baseline_policy(config, store)
        default_gate = _ensure_default_gate(store)

        col_raw = store.get_workload_collection(req.collection_id)
        if col_raw is None:
            raise HTTPException(status_code=404, detail="Workload collection not found.")
        collection = WorkloadCollectionDetail.model_validate(col_raw)

        b_raw = store.get_policy_version(req.baseline_policy_id, req.baseline_version)
        c_raw = store.get_policy_version(req.candidate_policy_id, req.candidate_version)
        if b_raw is None or c_raw is None:
            raise HTTPException(status_code=404, detail="Baseline or candidate version not found.")
        baseline_ver = PolicyVersionRecord.model_validate(b_raw)
        candidate_ver = PolicyVersionRecord.model_validate(c_raw)

        if req.gate_overrides is not None:
            gate_cfg = req.gate_overrides
        elif req.gate_id:
            g_raw = store.get_promotion_gate(req.gate_id)
            if g_raw is None:
                raise HTTPException(status_code=404, detail="Promotion gate config not found.")
            gate_cfg = PromotionGateConfig.model_validate(g_raw)
        else:
            gate_cfg = default_gate

        return await eval_service.evaluate(
            collection=collection,
            baseline=baseline_ver,
            candidate=candidate_ver,
            routing_strategy=req.routing_strategy,
            gate_config=gate_cfg,
        )

    @router.get("/api/policy-evaluations")
    async def list_policy_evaluations(limit: int = 50) -> dict[str, Any]:
        items = store.list_policy_evaluations(limit=limit)
        return {
            "evaluations": [PolicyEvaluationSummary.model_validate(i).model_dump() for i in items],
        }

    @router.get(
        "/api/policy-evaluations/{evaluation_id}",
        response_model=PolicyEvaluationDetail,
    )
    async def get_policy_evaluation(evaluation_id: str) -> PolicyEvaluationDetail:
        raw = store.get_policy_evaluation(evaluation_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Policy evaluation not found.")
        return PolicyEvaluationDetail.model_validate(raw)

    # ---- Sprint 8: Cross-Evaluation Policy Benchmark & Evidence Explorer ----

    benchmark_service = PolicyBenchmarkService(store)

    @router.post(
        "/api/policy-benchmarks",
        response_model=PolicyBenchmarkReportRecord,
        status_code=201,
    )
    async def create_policy_benchmark(
        req: PolicyBenchmarkCreateRequest,
    ) -> PolicyBenchmarkReportRecord:
        try:
            return benchmark_service.create_benchmark_report(req)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/api/policy-benchmarks")
    async def list_policy_benchmarks(
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        return {"reports": store.list_policy_benchmark_reports(limit=limit)}

    @router.get(
        "/api/policy-benchmarks/{report_id}",
        response_model=PolicyBenchmarkReportRecord,
    )
    async def get_policy_benchmark(report_id: str) -> PolicyBenchmarkReportRecord:
        raw = store.get_policy_benchmark_report(report_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Policy benchmark report not found.")
        return PolicyBenchmarkReportRecord.model_validate(raw)

    return router

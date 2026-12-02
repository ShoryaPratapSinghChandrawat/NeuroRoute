"""Single-process bounded SQLite-backed async job worker with claiming & recovery."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

from neuroroute.api.routes_policies import _ensure_baseline_policy, _ensure_default_gate
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.jobs.schemas import EvaluationJobRecord, EvaluationJobSubmitRequest
from neuroroute.policies.engine import PolicyEvaluationService
from neuroroute.policies.schemas import (
    PolicyEvaluationRequest,
    PolicyVersionRecord,
    PromotionGateConfig,
)
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.rollouts.service import RolloutGovernanceService
from neuroroute.storage.db import RunStore
from neuroroute.workloads.replay import WorkloadReplayService
from neuroroute.workloads.schemas import ReplayRequest, WorkloadCollectionDetail


class EvaluationJobManager:
    """Manages durable async evaluation jobs with bounded concurrency and restart recovery."""

    def __init__(
        self,
        config: AppConfig,
        registry: ProviderRegistry,
        retriever: HybridRetriever,
        store: RunStore,
        *,
        max_concurrency: int = 2,
    ) -> None:
        self.config = config
        self.registry = registry
        self.retriever = retriever
        self.store = store
        self._sem = asyncio.Semaphore(max_concurrency)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.replay_service = WorkloadReplayService(config, registry, retriever, store)
        self.policy_eval_service = PolicyEvaluationService(config, registry, retriever, store)
        self.rollout_service = RolloutGovernanceService(config, registry, retriever, store)

    def recover_interrupted_jobs(self) -> int:
        """Mark any jobs left in 'running' state after a restart as 'interrupted'."""
        return self.store.mark_running_jobs_interrupted()

    def submit_job(
        self,
        req: EvaluationJobSubmitRequest,
        *,
        auto_schedule: bool = True,
    ) -> EvaluationJobRecord:
        """Persist a new queued job (deduplicated by idempotency_key) and schedule execution."""
        if self.config.provider_mode != "mock":
            raise ValueError(
                f"Sprint 4 evaluation jobs require provider_mode='mock' "
                f"(got '{self.config.provider_mode}')."
            )
        if req.idempotency_key:
            existing = self.store.get_evaluation_job_by_idempotency_key(req.idempotency_key)
            if existing is not None:
                return EvaluationJobRecord.model_validate(existing)

        now_iso = datetime.now(UTC).isoformat()
        job = EvaluationJobRecord(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            job_type=req.job_type,
            idempotency_key=req.idempotency_key,
            status="queued",
            progress_pct=0,
            current_stage="queued",
            attempt_count=0,
            execution_kind="simulated_mock",
            payload=req.payload,
            created_at=now_iso,
        )
        self.store.create_evaluation_job(job.model_dump(mode="json"))

        if auto_schedule:
            try:
                loop = asyncio.get_running_loop()
                task = loop.create_task(self.run_job(job.job_id))
                self._tasks[job.job_id] = task
            except RuntimeError:
                pass
        return job

    def cancel_job(self, job_id: str) -> EvaluationJobRecord:
        raw = self.store.get_evaluation_job(job_id)
        if raw is None:
            raise LookupError(f"Job '{job_id}' not found.")
        job = EvaluationJobRecord.model_validate(raw)
        if job.status in ("succeeded", "failed", "cancelled"):
            return job
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        now_iso = datetime.now(UTC).isoformat()
        updated = self.store.update_evaluation_job_status(
            job_id=job_id,
            status="cancelled",
            progress_pct=job.progress_pct,
            stage="cancelled",
            message="Job cancelled by operator.",
            completed_at=now_iso,
        )
        assert updated is not None
        return EvaluationJobRecord.model_validate(updated)

    async def run_job(self, job_id: str) -> EvaluationJobRecord | None:
        """Claim and execute a queued job with bounded concurrency."""
        async with self._sem:
            claimed = self.store.claim_evaluation_job(job_id)
            if not claimed:
                raw = self.store.get_evaluation_job(job_id)
                return EvaluationJobRecord.model_validate(raw) if raw else None

            raw = self.store.get_evaluation_job(job_id)
            assert raw is not None
            job = EvaluationJobRecord.model_validate(raw)

            try:
                self.store.update_evaluation_job_status(
                    job_id=job_id,
                    status="running",
                    progress_pct=25,
                    stage="executing",
                    message=f"Executing {job.job_type}.",
                )
                ref_id, ref_type = await self._dispatch_job(job)
                now_iso = datetime.now(UTC).isoformat()
                done = self.store.update_evaluation_job_status(
                    job_id=job_id,
                    status="succeeded",
                    progress_pct=100,
                    stage="completed",
                    message=f"Completed {job.job_type} -> {ref_id}.",
                    result_ref_id=ref_id,
                    result_ref_type=ref_type,
                    completed_at=now_iso,
                )
                return EvaluationJobRecord.model_validate(done) if done else None
            except asyncio.CancelledError:
                now_iso = datetime.now(UTC).isoformat()
                self.store.update_evaluation_job_status(
                    job_id=job_id,
                    status="cancelled",
                    progress_pct=job.progress_pct,
                    stage="cancelled",
                    message="Job cancelled during execution.",
                    completed_at=now_iso,
                )
                return None
            except Exception as exc:
                now_iso = datetime.now(UTC).isoformat()
                done = self.store.update_evaluation_job_status(
                    job_id=job_id,
                    status="failed",
                    progress_pct=100,
                    stage="failed",
                    message="Job execution failed.",
                    error_code=type(exc).__name__,
                    error_detail=str(exc)[:300],
                    completed_at=now_iso,
                )
                return EvaluationJobRecord.model_validate(done) if done else None
            finally:
                self._tasks.pop(job_id, None)

    async def _dispatch_job(self, job: EvaluationJobRecord) -> tuple[str, str]:
        p: dict[str, Any] = job.payload
        if job.job_type == "workload_replay":
            req = ReplayRequest.model_validate(p)
            col_raw = self.store.get_workload_collection(req.collection_id)
            if col_raw is None:
                raise LookupError("Workload collection not found.")
            col = WorkloadCollectionDetail.model_validate(col_raw)
            res = await self.replay_service.replay_collection(col, req.candidate_modes)
            return res.replay_id, "workload_replay"

        if job.job_type == "policy_evaluation":
            _ensure_baseline_policy(self.config, self.store)
            default_gate = _ensure_default_gate(self.store)
            req = PolicyEvaluationRequest.model_validate(p)
            col_raw = self.store.get_workload_collection(req.collection_id)
            b_raw = self.store.get_policy_version(req.baseline_policy_id, req.baseline_version)
            c_raw = self.store.get_policy_version(req.candidate_policy_id, req.candidate_version)
            if col_raw is None or b_raw is None or c_raw is None:
                raise LookupError("Collection, baseline, or candidate version not found.")
            gate_cfg = req.gate_overrides or default_gate
            res = await self.policy_eval_service.evaluate(
                collection=WorkloadCollectionDetail.model_validate(col_raw),
                baseline=PolicyVersionRecord.model_validate(b_raw),
                candidate=PolicyVersionRecord.model_validate(c_raw),
                routing_strategy=req.routing_strategy,
                gate_config=gate_cfg,
            )
            return res.evaluation_id, "policy_evaluation"

        # rollout_simulation
        rollout_id = str(p.get("rollout_id", ""))
        raw_gate = p.get("gate_overrides")
        gate_ov = PromotionGateConfig.model_validate(raw_gate) if raw_gate else None
        sim = await self.rollout_service.simulate_rollout(rollout_id, gate_overrides=gate_ov)
        return sim.simulation_id, "rollout_simulation"

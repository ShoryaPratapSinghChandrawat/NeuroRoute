"""Durable single-process SQLite-backed asynchronous evaluation job worker (Sprint 5).

Architecture note:
This is a single-process worker managed by the FastAPI application lifespan.
Jobs are persisted in SQLite and claimed atomically with `BEGIN IMMEDIATE` CAS
so concurrent coroutines in the process cannot double-claim a job. Multi-process
distributed coordination is intentionally out of scope for this offline SQLite build.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime
from typing import Any

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import AppConfig
from neuroroute.jobs.schemas import (
    EvaluationJobRecord,
    EvaluationJobSubmitRequest,
    JobCancelRequest,
    RolloutSimulationJobPayload,
    compute_job_fingerprint,
    validate_job_payload,
)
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
    """Manages durable offline mock evaluation jobs and a background consumer loop."""

    def __init__(
        self,
        config: AppConfig,
        registry: ProviderRegistry,
        retriever: HybridRetriever,
        store: RunStore,
        *,
        max_concurrency: int = 2,
        poll_interval_s: float = 0.05,
    ) -> None:
        self.config = config
        self.registry = registry
        self.retriever = retriever
        self.store = store
        self.max_concurrency = max(1, max_concurrency)
        self.poll_interval_s = poll_interval_s
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._wakeup: asyncio.Event | None = None
        self._stop_event: asyncio.Event | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self.replay_service = WorkloadReplayService(config, registry, retriever, store)
        self.policy_eval_service = PolicyEvaluationService(config, registry, retriever, store)
        self.rollout_service = RolloutGovernanceService(config, registry, retriever, store)

    def recover_interrupted_jobs(self) -> int:
        """Mark any jobs left in 'running' state after a restart as 'interrupted'."""
        return self.store.mark_running_jobs_interrupted()

    async def start_worker(self) -> None:
        """Start the background queue consumer loop inside the running event loop."""
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._wakeup = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._loop_task = asyncio.create_task(self._worker_loop(), name="neuroroute-job-worker")

    async def stop_worker(self) -> None:
        """Stop the background queue consumer loop cleanly during app shutdown."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._wakeup is not None:
            self._wakeup.set()
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        for task in list(self._active_tasks.values()):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._active_tasks.clear()

    def _notify_worker(self) -> None:
        if self._wakeup is not None:
            self._wakeup.set()

    def submit_job(
        self,
        req: EvaluationJobSubmitRequest,
        *,
        auto_schedule: bool = True,
    ) -> EvaluationJobRecord:
        """Validate payload strictly, enforce idempotency fingerprint, persist, and wake worker."""
        if self.config.provider_mode != "mock":
            raise ValueError(
                f"Sprint 5 evaluation jobs require provider_mode='mock' "
                f"(got '{self.config.provider_mode}')."
            )

        # Strict typed validation BEFORE queue insertion
        normalized_payload = validate_job_payload(req.job_type, req.payload)
        fingerprint = compute_job_fingerprint(req.job_type, normalized_payload)

        if req.idempotency_key:
            existing = self.store.get_evaluation_job_by_idempotency_key(req.idempotency_key)
            if existing is not None:
                existing_fp = existing.get("payload_fingerprint") or compute_job_fingerprint(
                    existing["job_type"], existing.get("payload", {})
                )
                if existing_fp != fingerprint:
                    raise ValueError(
                        f"Idempotency key '{req.idempotency_key}' was already used with a "
                        "different request payload."
                    )
                return EvaluationJobRecord.model_validate(existing)

        now_iso = datetime.now(UTC).isoformat()
        job = EvaluationJobRecord(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            job_type=req.job_type,
            idempotency_key=req.idempotency_key,
            payload_fingerprint=fingerprint,
            status="queued",
            progress_pct=0,
            current_stage="queued",
            attempt_count=0,
            execution_kind="simulated_mock",
            payload=normalized_payload,
            created_at=now_iso,
        )
        self.store.create_evaluation_job(job.model_dump(mode="json"))
        if auto_schedule:
            self._notify_worker()
        return job

    def cancel_job(
        self, job_id: str, req: JobCancelRequest | None = None
    ) -> EvaluationJobRecord:
        """Concurrency-safe cancellation of a queued or running job."""
        body = req or JobCancelRequest()
        updated = self.store.cancel_job_atomic(job_id, body.actor, body.reason)
        if updated is None:
            raise LookupError(f"Job '{job_id}' not found.")
        task = self._active_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return EvaluationJobRecord.model_validate(updated)

    def retry_job(self, job_id: str) -> EvaluationJobRecord:
        """Explicitly re-queue an interrupted job and wake the worker."""
        updated = self.store.retry_interrupted_job_atomic(job_id)
        if updated is None:
            raise LookupError(f"Job '{job_id}' not found.")
        self._notify_worker()
        return EvaluationJobRecord.model_validate(updated)

    async def _worker_loop(self) -> None:
        assert self._wakeup is not None and self._stop_event is not None
        while not self._stop_event.is_set():
            claimed_any = False
            while not self._stop_event.is_set():
                if len(self._active_tasks) >= self.max_concurrency:
                    break
                claimed = self.store.claim_next_queued_job()
                if claimed is None:
                    break
                claimed_any = True
                job_id = claimed["job_id"]
                task = asyncio.create_task(
                    self._execute_claimed_job(claimed),
                    name=f"neuroroute-job-{job_id}",
                )
                self._active_tasks[job_id] = task
                task.add_done_callback(lambda _t, jid=job_id: self._on_job_done(jid))

            if not claimed_any:
                self._wakeup.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._wakeup.wait(), timeout=self.poll_interval_s)

    def _on_job_done(self, job_id: str) -> None:
        self._active_tasks.pop(job_id, None)
        self._notify_worker()

    async def _execute_claimed_job(self, job_dict: dict[str, Any]) -> None:
        job_id = job_dict["job_id"]
        job_type = job_dict["job_type"]
        payload = job_dict.get("payload", {})
        async with self._sem:
            try:
                if not self.store.update_running_job_progress(
                    job_id, 20, "executing", f"Executing {job_type}."
                ):
                    return

                result_ref: dict[str, Any]
                if job_type == "workload_replay":
                    req = ReplayRequest.model_validate(payload)
                    col_raw = self.store.get_workload_collection(req.collection_id)
                    if col_raw is None:
                        raise LookupError(f"Workload collection '{req.collection_id}' not found.")
                    col = WorkloadCollectionDetail.model_validate(col_raw)
                    res = await self.replay_service.replay_collection(col, req.candidate_modes)
                    result_ref = {
                        "type": "workload_replay",
                        "replay_id": res.replay_id,
                        "collection_id": res.collection_id,
                        "execution_kind": res.execution_kind,
                    }
                elif job_type == "policy_evaluation":
                    req_ev = PolicyEvaluationRequest.model_validate(payload)
                    col_raw = self.store.get_workload_collection(req_ev.collection_id)
                    if col_raw is None:
                        raise LookupError(
                            f"Workload collection '{req_ev.collection_id}' not found."
                        )
                    base_raw = self.store.get_policy_version(
                        req_ev.baseline_policy_id, req_ev.baseline_version
                    )
                    cand_raw = self.store.get_policy_version(
                        req_ev.candidate_policy_id, req_ev.candidate_version
                    )
                    if base_raw is None or cand_raw is None:
                        raise LookupError("Baseline or candidate policy version not found.")
                    gate_cfg = req_ev.gate_overrides or PromotionGateConfig(
                        gate_id="default", name="Default Promotion Gate"
                    )
                    res_ev = await self.policy_eval_service.evaluate(
                        collection=WorkloadCollectionDetail.model_validate(col_raw),
                        baseline=PolicyVersionRecord.model_validate(base_raw),
                        candidate=PolicyVersionRecord.model_validate(cand_raw),
                        routing_strategy=req_ev.routing_strategy,
                        gate_config=gate_cfg,
                    )
                    result_ref = {
                        "type": "policy_evaluation",
                        "evaluation_id": res_ev.evaluation_id,
                        "overall_gate_status": res_ev.overall_gate_status,
                        "recommendation": res_ev.recommendation,
                    }
                elif job_type == "rollout_simulation":
                    req_sim = RolloutSimulationJobPayload.model_validate(payload)
                    res_sim = await self.rollout_service.simulate_rollout(
                        req_sim.rollout_id,
                        actor=req_sim.actor,
                        gate_overrides=req_sim.gate_overrides,
                    )
                    result_ref = {
                        "type": "rollout_simulation",
                        "simulation_id": res_sim.simulation_id,
                        "rollout_id": res_sim.rollout_id,
                        "overall_gate_status": res_sim.overall_gate_status,
                        "auto_paused": res_sim.auto_paused,
                    }
                else:
                    raise ValueError(f"Unsupported job_type: {job_type}")

                self.store.complete_job_atomic(
                    job_id, new_status="succeeded", result_ref=result_ref
                )
            except asyncio.CancelledError:
                # Job was cancelled via cancel_job_atomic or shutdown; do not overwrite.
                return
            except Exception as exc:  # noqa: BLE001
                self.store.complete_job_atomic(
                    job_id, new_status="failed", error_detail=str(exc)
                )

# NeuroRoute Requirements Traceability Matrix

| Requirement | Status | Code Reference | Tests | Results / Notes |
|---|---|---|---|---|
| **(a) Adaptive multi-tier routing (S/M/L)** | **MET** | `backend/neuroroute/router/complexity.py`, `planner.py`, `policy.py` | `test_router.py`, `test_policy.py` | Verified in MOCK (`adaptive_cold`, overhead `0.075 ms` p95). |
| **(b) Dynamic DAG execution & escalation** | **MET** | `backend/neuroroute/router/policy.py`, `components/verify.py` | `test_policy.py`, `test_phase4_hardening.py` | Escalation + replay (`results/forced_escalation_replay.json`) verified. |
| **(c) Multimodal inputs (Vision + ASR)** | **PARTIALLY MET** | `backend/neuroroute/components/vision.py`, `api/routes.py` | `test_api.py` (image validation, decompression bomb) | **Vision: DONE.** **ASR: CUT** (explicitly scoped out; disabled-modality attachments rejected cleanly). |
| **(d) Hybrid KB retrieval + deterministic tools** | **MET** | `backend/neuroroute/components/retriever.py`, `tools.py` | `test_retrieval_and_tools.py` | Dense + BM25 with calibrated `tau_kb=0.3157`; Zentara Pro/Edge/Enterprise grounding tests pass. |
| **(e) Independent verification & abstention** | **MET** | `backend/neuroroute/components/verify.py`, `config/prompts/verify_v1.yaml` | `test_phase4_hardening.py`, `test_policy.py` | Separate generator/verifier model families; high-risk abstains when verifier unavailable. |
| **(f) Cost/latency telemetry & PaidSpendGuard** | **MET** | `backend/neuroroute/core/cost.py`, `providers/registry.py` | `test_cost_and_guard.py` | Atomic ledger, unknown-billing block, cache-neutral latency (`accumulated_attempt_latency_ms`). |
| **(g) Evaluation harness & reporting** | **MET (MOCK) / PENDING (LIVE)** | `backend/neuroroute/eval/run_eval.py`, `metrics.py`, `report.py` | `test_eval.py` | MOCK `val` (`n=32`) + 8 PNG charts complete; LIVE `val`/`test` `PENDING` API keys. |
| **(h) Interactive Web UI (Playground, Compare, Eval, Components)** | **MET** | `frontend/src/pages/*.tsx`, `components/ExecutionGraph.tsx` | `vitest` (7/7), `tsc --noEmit`, `vite build` | Chromium Playwright E2E `NOT RUN` in sandbox (6 tests discovered; see `docs/LOCAL_BROWSER_ACCEPTANCE.md`). |
| **(i) Optional learned router & self-consistency** | **DEFERRED** | N/A | N/A | Explicitly deferred per SPEC (`adaptive_trained` skipped). |

# Controlled Rollout & Policy Lifecycle Governance

This document describes the Sprint 3 governance layer implemented in `backend/neuroroute/policies/applicability.py`, `backend/neuroroute/rollouts/`, `backend/neuroroute/api/routes_rollouts.py`, and `frontend/src/pages/RolloutControlCenterPage.tsx`.

## 1. Policy Parameter Applicability Matrix

Not every routing strategy consumes every `PolicyParameters` field. Query `GET /api/policy-applicability` for the machine-readable matrix:

- **`adaptive`**: Consumes `tau_route`, `tau_accept`, `tau_abstain`, `epsilon`, `tau_kb`, `self_consistency_k`, `max_cost_units`, `max_latency_ms`, and `max_escalations`.
- **`static_rules`**: Consumes `tau_accept`, `tau_abstain`, `max_cost_units`, and `max_latency_ms`. Ignores `tau_route`, `epsilon`, `tau_kb`, `self_consistency_k`, and `max_escalations`.
- **`fixed_small` / `fixed_medium` / `fixed_large` / `fixed_max`**: Consume `tau_accept` (low-risk), `tau_abstain`, `max_cost_units`, and `max_latency_ms`. Ignore `tau_route`, `epsilon`, `tau_kb`, `self_consistency_k`, and `max_escalations`.

## 2. Policy Lifecycle State Machine

Every policy version transitions only along validated edges (`ALLOWED_POLICY_TRANSITIONS`):

- `active_baseline`: Immutable (no transitions permitted).
- `draft` -> `evaluated` | `archived`
- `evaluated` -> `approved_for_shadow` (requires a `PASS`ing `evaluation_id`) | `archived`
- `approved_for_shadow` -> `shadow_configured` | `archived`
- `shadow_configured` -> `canary_configured` | `paused` | `rolled_back` | `archived`
- `canary_configured` -> `paused` | `rolled_back` | `archived`
- `paused` -> `shadow_configured` | `canary_configured` | `rolled_back` | `archived`
- `rolled_back` -> `archived`

Every transition atomically updates `routing_policy_versions.status` and appends an immutable row to `policy_audit_events`.

## 3. Controlled Rollout & Deterministic Cohort Assignment

- Supported stages: `1%`, `5%`, `10%`, `25%`, `50%`, `100%`.
- Cohort assignment (`assign_cohort`): computes `bucket = int(sha256(f"{rollout_id}:{cohort_seed}:{cohort_key}")[:8], 16) % 100`. Workloads with `bucket < rollout_pct` are assigned to `candidate`; others to `baseline`.
- Increasing `rollout_pct` is strictly monotonic: workloads already in `candidate` remain in `candidate`.

## 4. Shadow/Canary Simulation, Safety Gates, Auto-Pause & Rollback

- **Shadow simulation**: runs baseline and candidate on identical full workload collections without implying candidate answers were served to users.
- **Canary simulation**: splits the collection by deterministic cohort assignment and evaluates safety gates on the resulting telemetry.
- **Automatic pause**: any `FAIL` or `BLOCKED` safety gate automatically pauses the rollout, records the exact failing gate names, and blocks `advance` and `resume`.
- **Idempotent rollback**: `POST /api/rollouts/{rollout_id}/rollback` validates the known-good fallback policy version, transitions the rollout and policy version to `rolled_back`, and returns idempotently on repeated calls.

## 5. Offline/Mock Limitations

- All Sprint 3 rollouts set `production_traffic_enabled = False` and execute offline with the mock provider (`execution_kind = "simulated_mock"`).
- Simulated `PASS` results qualify a policy only for offline shadow/canary simulation and **never** authorize production traffic activation.
- Paid provider dispatch remains permanently blocked (`paid_dispatch_not_supported`).

## 6. Sprint 4: Reliability, Telemetry, Async Jobs & Operator Approvals

- **Strict Offline Mock Boundary**: Rollout creation, simulation, and async evaluation jobs enforce `provider_mode == "mock"` and reject non-mock or mismatched source evaluations with HTTP `409 Conflict`.
- **Canary Metric Semantics**:
  - Categories missing on either baseline or candidate side are marked `insufficient_evidence`.
  - Empty cohorts yield `INSUFFICIENT_DATA` (distinguished from execution failures which yield `BLOCKED`).
  - Relative cost comparisons normalize to per-workload `mean_relative_cost_units` when cohort sizes differ.
  - At `100%` canary assignment, the pinned source evaluation baseline summary/outcomes are used as the baseline reference.
  - Rollout metrics report `health_status = "insufficient_evidence"` (never `healthy_simulated`) when the latest gate status is `INSUFFICIENT_DATA`.
- **Atomic State Transitions**: Rollout advance, pause, resume, rollback, and auto-pause execute inside SQLite `BEGIN IMMEDIATE` transactions with compare-and-swap guards so rollout status, policy lifecycle status, and audit events cannot diverge.
- **Evidence-Bound Operator Approvals**: `POST /api/approvals`, `GET /api/approvals`, `POST /api/approvals/{id}/revoke`, and `GET /api/approvals/{id}/events` bind approvals to immutable policy/baseline/collection/evaluation hashes. Identity mode is explicitly labeled `local_operator_self_assertion` (unverified local operator label, not SSO/RBAC).
- **Durable Async Evaluation Jobs**: `POST /api/jobs/evaluations` returns HTTP `202 Accepted` with SQLite-backed persistence, idempotency keys, cancellation (`POST /api/jobs/{id}/cancel`), and startup restart recovery (`recover_interrupted_jobs()` marking stale `running` jobs as `interrupted`).
- **Historical Telemetry & Regression Alerts**: Every simulation appends a `TelemetrySnapshot` (`GET /api/rollouts/{id}/telemetry`) and evaluates deterministic deduplicated `RegressionAlert`s (`GET /api/alerts`, `POST /api/alerts/{id}/acknowledge`, `POST /api/alerts/{id}/resolve`).

## 7. Sprint 5: Operational Job Execution & Approval-Enforced Governance

- **Single-Process Lifespan-Managed Async Worker**: `EvaluationJobManager` starts a background SQLite polling/event-driven consumer loop inside FastAPI's `lifespan` startup hook and stops it cleanly on shutdown. Jobs are claimed atomically via `BEGIN IMMEDIATE` CAS (`claim_next_queued_job`) with bounded concurrency (`asyncio.Semaphore`). This is explicitly a single-process architecture (multi-process distributed coordination is out of scope).
- **Strict Payload Validation & Idempotency Fingerprints**: `workload_replay`, `policy_evaluation`, and `rollout_simulation` payloads are strictly validated before queue insertion (HTTP `422` on invalid payloads). Idempotency keys are bound to a canonical SHA-256 request fingerprint; reusing a key with a different payload returns HTTP `409 Conflict`.
- **Safe Cancellation & Restart Recovery**: `complete_job_atomic` requires `status = 'running'` so an in-flight worker can never overwrite a `cancelled` job as `succeeded`. Interrupted jobs (`recover_interrupted_jobs()`) are never silently marked succeeded and require explicit retry via `POST /api/jobs/{job_id}/retry`.
- **Mandatory Operator Approval & Revocation Cascade**: `approval_id` is mandatory for rollout creation (missing/rejected/revoked/mismatched returns HTTP `409`). Revoking an approval (`POST /api/approvals/{id}/revoke`) atomically pauses active associated rollouts, appends rollout and policy lifecycle audit events, and blocks subsequent `simulate`, `advance`, and `resume` calls with HTTP `409`. Approvals remain explicitly labeled `local_operator_self_assertion` (unverified local operator label, not SSO/RBAC).
- **Atomic Rollout Creation & Simulation CAS**: `create_rollout_atomic` commits rollout + policy lifecycle transitions together. `commit_rollout_simulation_atomic` enforces expected-state CAS (`status` + `updated_at`) across simulation, rollout update, rich baseline-vs-candidate `TelemetrySnapshot`, and optional auto-pause policy transition so stale simulations cannot overwrite newer rollbacks, pauses, or revocations.
- **Concurrency-Safe Alert Deduplication**: `save_regression_alert_dedup_atomic` checks for unresolved alerts inside `BEGIN IMMEDIATE` so concurrent simulations cannot create duplicate open/acknowledged alerts for the same `(rollout_id, dedup_key)`.

## 8. Sprint 6: Transactional Governance Integrity & Offline Spend-Cap Readiness

- **Transactional Approval Enforcement (`BEGIN IMMEDIATE`)**: `RolloutCreateRequest.approval_id` is structurally required (HTTP `422` if omitted; HTTP `409` if revoked/inactive/mismatched). `create_rollout_atomic()`, `commit_rollout_simulation_atomic()`, and `execute_rollout_transition_atomic()` (for `advance`/`resume`) verify `policy_approvals.decision == "approved"` and immutable evidence bindings **inside the SQLite `BEGIN IMMEDIATE` write transaction**. Safety stop/reversal (`pause` and `rollback`) never require an active approval. Revoking an approval on an already-paused rollout preserves its `paused` state and original `pause_reason` while appending an explicit `approval_revoked_while_paused` timeline event.
- **Atomic Idempotent Job Submission & Graceful Shutdown**: `create_evaluation_job_idempotent()` executes idempotency-key lookup, payload-fingerprint comparison (HTTP `409` on mismatch), and job insertion inside one `BEGIN IMMEDIATE` transaction so simultaneous submissions never raise unhandled HTTP `500` errors. `EvaluationJobManager.stop_worker()` cancels active tasks and atomically marks any remaining `running` jobs `interrupted` without overwriting terminal states. Explicit retry resets `started_at`, `progress_pct`, and `completed_at` while preserving monotonic `attempt_count`.
- **Offline Spend-Cap Planner (`POST/GET /api/spend-cap-plans`)**: Computes deterministic preflight cost exposure in **simulated relative cost units (RCU)** from pinned offline `simulated_mock` source evaluations (`shadow`: `N * baseline + N * candidate`; `canary`: `N * (1 - p) * baseline + N * p * candidate`). Missing cost evidence produces `INSUFFICIENT_EVIDENCE` (never silently coerced to `0`). Passing a spend-cap preflight never bypasses operator approvals or enables live/paid provider dispatch (`paid_dispatch_not_supported` remains permanently enforced).

## 9. Sprint 7: Spend Scenario Explorer & Release-Grade Governance

- **Root-Level Offline CI**: `.github/workflows/ci.yml` installs backend dependencies from the root `requirements.txt` (`python -m pip install -r requirements.txt`) and runs Ruff, `scripts/check_readme_numbers.py`, and the complete `pytest` suite under `NEUROROUTE_PROVIDER_MODE=mock` alongside frontend `tsc --noEmit`, Vitest, and Vite production builds — with zero secrets or live provider access.
- **Full Transaction-Level Approval & Evidence Verification**: `RunStore._verify_approval_binding_tx()` runs inside `BEGIN IMMEDIATE` across `create_rollout_atomic()`, `commit_rollout_simulation_atomic()`, and `execute_rollout_transition_atomic()` (for `advance`/`resume`, never for `pause`/`rollback`), verifying the persisted rollout's `approval_id`, `decision == "approved"`, source evaluation ID, candidate/fallback policy IDs/versions/hashes, collection ID/hash, routing strategy, `execution_kind == "simulated_mock"`, and `gate_status == "PASS"`. Distinguishable HTTP `409` conflict codes (`missing_approval`, `revoked_approval`, `evidence_mismatch`, `concurrent_state_change`) are surfaced without hiding database errors.
- **Deterministic Concurrency Ordering Guarantees**:
  - *Create vs Revoke*: If create wins, revocation pauses the rollout; if revoke wins, create fails with HTTP `409` leaving zero rollout rows.
  - *Resume vs Revoke*: If revoke wins, resume fails with HTTP `409`; if resume wins, revocation immediately pauses the rollout again.
  - *Simulation vs Revoke*: If revocation occurs before simulation commit, the commit is rejected with zero partial simulation/telemetry/timeline rows; if simulation commits first, it remains valid historical evidence while revocation pauses the rollout.
- **Spend Scenario Explorer (`POST/GET /api/spend-scenario-reports`)**: Compares `shadow` and all six canary stages (`1%, 5%, 10%, 25%, 50%, 100%`) using decimal-safe arithmetic rounded consistently to 6 decimal places (`sprint7_rcu_decimal_v1`). Percentages represent **expected exposure weights** (`N*(1-p)*B + N*p*C`), not deterministic cohort counts. **Cost-cap result** (`PASS`/`BLOCKED`/`INSUFFICIENT_EVIDENCE`) is always displayed independently from the **source evaluation gate**; a scenario `PASS` is never rollout authorization and never enables live/paid provider dispatch.

## 10. Sprint 8: Cross-Evaluation Policy Benchmark & Evidence Explorer

- **Strict Benchmark Compatibility (`POST/GET /api/policy-benchmarks`)**: All evaluations in a benchmark suite must share the exact `collection_id`, `collection_hash`, `baseline_policy_id`, `baseline_version`, `baseline_hash`, `routing_strategy`, `execution_kind == "simulated_mock"`, and `provider_mode == "mock"`. Incompatible selections return HTTP `409` with the exact mismatching field; duplicate or malformed selections return HTTP `422`; unknown evaluation/report IDs return HTTP `404`.
- **Sample-Count-Aware Aggregation & Missing Evidence**: Candidate metrics are computed from persisted per-workload outcomes (retaining `sample_count` and `graded_workload_count`). Unavailable measurements remain `null` / `INSUFFICIENT_EVIDENCE` and are never coerced to `0`.
- **Deterministic Pareto-Dominance Analysis**: Evaluates candidates across 5 fixed directions (`success_rate` max, `grader_pass_rate` max, `mean_latency_ms` min, `mean_relative_cost_units` min, `failure_rate` min) with no weighted composite scores. Candidates are classified as `pareto_frontier`, `dominated`, or `non_comparable`. Source evaluation gate status and `promotion_eligible` remain independent of Pareto position; analytical benchmarking never authorizes rollout creation.
- **Category-Level Intelligence**: Compares every category against an explicit `min_category_samples` threshold (default `2`), surfacing `improved`, `regressed`, `neutral`, `insufficient_evidence`, and `absent_on_one_side` statuses so category regressions are never hidden behind aggregate metrics.
- **Immutable Reports & Collection-Hash Transaction Hardening**: Benchmark reports and their creation audit events are persisted atomically in SQLite (`policy_benchmark_reports`, `policy_benchmark_report_events`). Inside `RunStore._verify_approval_binding_tx()`, the authoritative `workload_collections.content_sha256` is always queried inside `BEGIN IMMEDIATE`, blocking stale collection evidence on rollout creation, simulation, and resume while preserving safety `pause` and `rollback`.






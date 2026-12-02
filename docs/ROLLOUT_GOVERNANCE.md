# Controlled Rollout & Policy Lifecycle Governance

This document describes the Sprint 3 governance layer implemented in `backend/neuroroute/policies/applicability.py`, `backend/neuroroute/rollouts/`, `backend/neuroroute/api/routes_rollouts.py`, and `frontend/src/pages/RolloutControlCenterPage.tsx`.

## 1. Policy Parameter Applicability Matrix

Not every routing strategy consumes every `PolicyParameters` field. Query `GET /api/policies/applicability` for the machine-readable matrix:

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

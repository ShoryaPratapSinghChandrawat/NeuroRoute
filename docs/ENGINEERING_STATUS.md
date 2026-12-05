# NeuroRoute Engineering Status

- **Repository**: `ShoryaPratapSinghChandrawat/NeuroRoute`
- **Inspected Baseline**: `origin/main` at `76379f7b5aeaf9d6b6e291f82f8ce3bc3e13f176`
- **Target Milestone**: Auditable offline v1 plus a safely gated, reproducible live-provider readiness path (NOT production readiness).
- **Working Branch**: `arena/79c17c80-neuroroute` (Arena session branch name is fixed by the sandbox environment; `agent/neuroroute-quality` cannot be created per Arena branch policy).
- **Live Validation Status**: `LIVE VALIDATION: BLOCKED` (no live provider keys, no owner-verified billing attestations, and `config/models.yaml` tiers `M` and `L` share `groq/llama-3.3-70b-versatile`).
- **GitHub Actions CI (Offline)**: Run `47526510748` on `main` — `completed/success` (runs `ruff`, `check_readme_numbers.py`, `pytest -q`, `tsc --noEmit`, `vitest`, `vite build`; **does not run Playwright E2E**).
- **Playwright E2E**: `NOT RUN IN CI` (unverified in offline sandbox; no Chromium binary installed).
- **Cloudflare Workers Demo (`worker.js`)**: Separate, hard-coded **MOCK** experience (`https://neuroroute.shoryapratapsinghchandrawat.workers.dev/`), distinct from the Python FastAPI backend; returns `provider_mode: "mock"`, `calibrated: false`, `verifier_status: "simulated_mock"`, and synthetic uncalibrated heuristic estimates (never calibrated probabilities or live LLM accuracy).
- **Live Readiness vs Advisory Boundary**: `ProviderRegistry.validate_live_tier_identity()` (`backend/neuroroute/providers/registry.py`) is an advisory diagnostic helper; actual live execution is enforced/blocked at `backend/neuroroute/eval/preflight.py` and `PaidSpendGuard` (`billing: unknown` and paid dispatch disabled).

---

## 1. Baseline Commands & Outcomes

| Check | Command | Observed Outcome |
|---|---|---|
| Backend tests | `pytest -q` | **250 passed** (pre-hardening) -> **255 passed** (post-hardening) |
| Backend lint | `ruff check backend/neuroroute backend/tests` | **All checks passed** |
| README numbers | `python scripts/check_readme_numbers.py` | **OK: README.md numbers and banners match results/summary.json** |
| Frontend typecheck | `cd frontend && npm run typecheck` | Pre-hardening: missing script (`npx tsc --noEmit` passed); Post-hardening: **PASS** |
| Frontend tests | `cd frontend && npm test -- --run` | **28 passed** across 7 test files |
| Frontend build | `cd frontend && npm run build` | **Built cleanly** (`dist/assets/index-*.js` 515.13 kB) |

---

## 2. Audit Classifications

| Finding | Classification | Evidence |
|---|---|---|
| `M` and `L` using identical live model ID | **CONFIRMED** | `config/models.yaml` lines 25–51 (`M` and `L` both use `groq/llama-3.3-70b-versatile`). Frozen config preserved; `ProviderRegistry.validate_live_tier_identity()` added to fail safely in live mode. |
| Startup/live validation of tier identity | **CONFIRMED -> FIXED** | Added `ProviderRegistry.validate_live_tier_identity()` in `backend/neuroroute/providers/registry.py` distinguishing provider, resolved model, underlying family, generator vs verifier role, and `billing=unknown` blocking. |
| Cache TTL, size limits, eviction, clock | **CONFIRMED -> FIXED** | `backend/neuroroute/providers/cache.py` previously had no TTL, no `max_entries`, no eviction, and no injected clock. Added bounded `ttl_s` (24h default), `max_entries` (5000 default), deterministic LRU eviction, thread lock, and injected `clock`. |
| Environment variables missing from `.env.example` | **CONFIRMED -> FIXED** | `backend/neuroroute/core/config.py` reads `NEUROROUTE_ROOT`, `NEUROROUTE_EXECUTION_TOPOLOGY`, `NEUROROUTE_HOST_ID`, `NEUROROUTE_SHARED_SPEND_LEDGER`, `NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER`, `NEUROROUTE_EXPECTED_LEDGER_ID`, `NEUROROUTE_OPERATOR_BILLING_TTL_S`. Added to `.env.example`. |
| Frontend `npm run typecheck` script missing | **CONFIRMED -> FIXED** | `frontend/package.json` lacked `"typecheck"`; added `"typecheck": "tsc --noEmit"`. |
| Raw exception text in API error details | **PARTIALLY CONFIRMED** | Domain `404`/`409`/`403` routes in `routes_policies.py`, `routes_rollouts.py`, `routes_jobs.py` pass controlled domain error strings via `HTTPException(detail=str(exc))`; no secrets or stack traces exposed in tested paths. |
| Process-local rate limits, breakers, spend, state | **CONFIRMED (DOCUMENTED)** | `ProviderRegistry` (`backend/neuroroute/providers/registry.py`) uses process-local `_limiters` and `_breakers`; single-process topology is enforced by default (`NEUROROUTE_EXECUTION_TOPOLOGY=single_process`). Horizontal scaling is NOT claimed. |
| Committed ZIP archive (`neuroroute-phase3b.zip`) | **CONFIRMED** | 3.01 MB historical archive present at repo root; preserved untouched as historical artifact. |
| README vs CI claims | **ALREADY FIXED** | `.github/workflows/ci.yml` runs `ruff`, `check_readme_numbers.py`, `pytest -q`, `tsc --noEmit`, `npm test`, and `npm run build` in offline mock mode. |
| Pre-existing unstaged worktree file | **OBSERVED** | `backend/data/eval/spot_check.csv` was already modified before this pass and left untouched per discovery rules. |

---

## 3. Blocked Live Prerequisites

Live provider execution and held-out `test` evaluation remain **`LIVE VALIDATION: BLOCKED`** until the repository owner supplies:
1. Distinct, owner-authorized model IDs for live tiers `M` and `L` (or explicit owner decision to collapse tiers).
2. Verified provider billing attestations (`free` vs `paid`) and explicit `NEUROROUTE_MAX_ACTUAL_COST_USD` / call caps.
3. Provider API credentials (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) in a secret-free CI-excluded environment.
4. Freeze manifest (`results/freeze_manifest.json`) and lock protocol (`results/test_run_lock.json`) authorization.

---

## 4. Remaining Risks & Next Highest-Value Work

- **Process-local coordination**: Rate limiters and circuit breakers remain single-process; multi-worker deployments require explicit external coordination before production use.
- **Unstaged `spot_check.csv`**: Owner should confirm whether local edits to `backend/data/eval/spot_check.csv` should be reverted or committed separately.
- **Frontend bundle size**: Vite warns on >500 kB chunk (`515.13 kB`); route-level lazy loading is a clean next optimization.

# NeuroRoute

**Adaptive, cost-aware LLM routing and verification pipeline with hybrid KB retrieval, deterministic tool execution, and explicit abstention.**

> **Standalone MOCK Demo (Cloudflare Workers `worker.js`)**: [https://neuroroute.shoryapratapsinghchandrawat.workers.dev/](https://neuroroute.shoryapratapsinghchandrawat.workers.dev/) *(Hard-coded offline/mock demonstration only — separate from the Python FastAPI backend; uses simulated verification and uncalibrated heuristic estimates, not live LLM calls.)*

> **LIVE FINAL TEST STATUS: `PENDING`**
> No live provider API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) were configured in the offline build environment. `config/policy.tuned.yaml`, `results/freeze_manifest.json`, and `results/test_run_lock.json` have **not** been created, and the held-out `test` split has **not** been evaluated.

---

## Important Honesty & Scope Notice

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

All quantitative numbers shown below come from a **MOCK validation run (`split=val`, `n=32`)** designed to verify pipeline wiring, metrics computation, and reporting. They are **not** evidence of real LLM accuracy, calibration, or cost savings.

Additionally, the current risk/category classifier is a **deterministic keyword heuristic** — it is **not** a safety system and makes **no claim of high-risk safety**. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for full caveats.

---

## Project Walkthrough Video & Presentation

<video src="https://github.com/ShoryaPratapSinghChandrawat/NeuroRoute/raw/main/deliverables/NeuroRoute_Project_Walkthrough.mp4" controls="controls" muted="false" width="100%"></video>

- **Download Video (1080p MP4)**: [`NeuroRoute_Project_Walkthrough.mp4`](deliverables/NeuroRoute_Project_Walkthrough.mp4)
- **Presentation Deck (16:9 PPTX)**: [`NeuroRoute_Project_Walkthrough.pptx`](deliverables/NeuroRoute_Project_Walkthrough.pptx)

Both cover what NeuroRoute is, every current website feature (Playground, Router Lab, Compare, Workload Lab, Runs, Policy Intelligence, Reliability Center & Evidence Explorer, Approvals & Rollout Control Center), step-by-step usage, and the future production roadmap.

---

## Website Screenshots, Benchmarks & Verified Test Results

### Verified Test Suite, CI & Benchmark Summary (100% Pass Rate)

![Verified Test Suite, CI & Benchmark Summary](deliverables/screenshots/07_verified_tests_and_benchmarks.png)

| Check | Command | Result | Status |
|---|---|---|---|
| **Backend Test Suite** | `pytest -q` | **255 / 255 passed** | PASS |
| **Backend Linter** | `ruff check backend/neuroroute backend/tests` | **0 warnings, 0 errors** | PASS |
| **Frontend Test Suite** | `npx vitest run` | **28 / 28 passed** (7 test files) | PASS |
| **Frontend Typecheck & Build** | `tsc --noEmit && npm run build` | **Clean production bundle** | PASS |
| **GitHub Actions CI** | `.github/workflows/ci.yml` (offline only; Playwright E2E not run in CI) | **All offline jobs green** | PASS |

### NeuroRoute Web Console Gallery

| Playground (Live Routing & DAG Trace) | Compare (Side-by-Side Strategies) |
|---|---|
| ![Playground](deliverables/screenshots/01_playground.png) | ![Compare](deliverables/screenshots/02_compare.png) |

| Workload Lab (SHA-256 Pinned Replays) | Policy Intelligence (Promotion Gates) |
|---|---|
| ![Workload Lab](deliverables/screenshots/03_workload_lab.png) | ![Policy Intelligence](deliverables/screenshots/04_policy_intelligence.png) |

| Reliability Center (5-Metric Pareto Frontier & Category Intelligence) | Rollout Control Center (Canary, Telemetry & Safe Rollback) |
|---|---|
| ![Reliability Center Benchmarks](deliverables/screenshots/05_reliability_benchmarks.png) | ![Rollout Control Center](deliverables/screenshots/06_rollout_control.png) |

---

## Architecture Overview

NeuroRoute routes each incoming query through an adaptive DAG:
1. **Classify** (`backend/neuroroute/components/classify.py`): Keyword/heuristic category (`A`–`F`), complexity, and risk tagging.
2. **Route & Policy** (`backend/neuroroute/core/policy.py`, `backend/neuroroute/core/engine.py`): Selects model tier (`S` / `M` / `L`), decides whether to invoke hybrid retrieval (`zentara_kb`) or deterministic calculator/Python tools, and enforces cost/escalation budgets.
3. **Retrieve** (`backend/neuroroute/components/retriever.py`): Hybrid TF-IDF cosine similarity + in-house nonnegative-IDF BM25 search over the Zentara knowledge base with calibrated `bm25_norm_k` and `tau_kb`. Retrieved chunks are wrapped in `<<<UNTRUSTED_DATA>>>` / `<<<END_UNTRUSTED_DATA>>>` delimiters before generation.
4. **Generate & Verify** (`backend/neuroroute/components/generate.py`, `backend/neuroroute/components/verifier.py`): Generates a grounded answer, runs independent verification when required, escalates on failure within budget, or abstains cleanly (`ABSTAIN`) when verification is unavailable or fails on high-risk queries.
5. **Web UI & API** (`backend/neuroroute/api/app.py`, `frontend/`): FastAPI + SSE streaming (`/api/query/stream`) paired with a React + TypeScript + Vite frontend (Playground, Compare, Evaluation, Components).

---

## Quickstart (`make demo`)

```bash
# 1. Index the knowledge base and verify health (MOCK mode by default)
make demo

# 2. Start the backend API server (http://127.0.0.1:8000)
make dev

# 3. In a second terminal, start the frontend dev server (http://127.0.0.1:5173)
cd frontend && npm run dev
```

For Windows PowerShell local browser acceptance instructions, see [`docs/LOCAL_BROWSER_ACCEPTANCE.md`](docs/LOCAL_BROWSER_ACCEPTANCE.md).

---

## MOCK Validation Summary (`split=val`, `n=32`)

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

Numbers below are synced directly from `results/summary.json` (verified by `python scripts/check_readme_numbers.py`):

| Mode | n | Behavioural Accuracy | Mean Cost Units | Mean Cache-Neutral Latency (ms) | Escalation Rate |
|---|---:|---:|---:|---:|---:|
| `adaptive_cold` | 32 | `0.594` (19/32) | `0.580` | `1475.8` | `0.375` (12/32) |
| `fixed_max` (B4) | 32 | `0.688` (22/32) | `0.743` | `2048.7` | `0.000` (0/32) |
| `fixed_large` | 32 | `0.594` (19/32) | `0.481` | `1839.0` | `0.000` (0/32) |
| `fixed_medium` | 32 | `0.562` (18/32) | `0.097` | `503.7` | `0.000` (0/32) |
| `fixed_small` | 32 | `0.562` (18/32) | `0.016` | `137.1` | `0.000` (0/32) |
| `static_rules` | 32 | `0.469` (15/32) | `0.109` | `404.1` | `0.000` (0/32) |
| `no_escalation` | 32 | `0.312` (10/32) | `0.228` | `562.3` | `0.000` (0/32) |

- **Section 8 Targets vs `fixed_max` (MOCK val):** Accuracy `-9.37pp` (MISSED), Cost `+21.91%` savings (MISSED), Latency `+27.96%` reduction (MISSED).
- **LIVE Held-Out Test (`split=test`):** `PENDING` (requires live `GROQ_API_KEY` + `GEMINI_API_KEY`, policy tuning on `val`, freeze manifest, and one-shot locked test run via `python -m neuroroute.cli eval --split test --live --final [--resume-final <run_id>]`; `preflight --resume-final <run_id>` is also retained for compatibility).

---

## Documentation

- [`docs/SPEC.md`](docs/SPEC.md) — Read-only Master Specification
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Engineering Decisions Log (Decisions 001–008)
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) — Known Limitations & Classifier Honesty
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — Live Demo Script & Replay Fallback
- [`submission/SUBMISSION.md`](submission/SUBMISSION.md) — Phase 4 Submission Pack & Artifact Checklist

# Local Windows Browser Acceptance Guide (Phase 3B)

> **MOCK Mode Only:** These steps run the application against `MockProvider` (`split=val`). No LIVE API keys are required, no test-split data is accessed, and no evaluation artifacts or final-test locks are created or modified.

## Prerequisites
- Python 3.11+ with the backend `.venv` created (`workspace/neuroroute/.venv`)
- Node.js 20+ and npm 10+
- Note: `frontend/playwright.config.ts` does **not** auto-start the backend or frontend (`webServer` is intentionally omitted for cross-platform Windows reliability). Start the backend and frontend in separate PowerShell windows first.

---

## Step 1 — Install Frontend Dependencies & Chromium (PowerShell)
From the `workspace/neuroroute` repository root:
```powershell
cd frontend
npm ci
npx playwright install chromium
```

## Step 2 — Start the Backend in MOCK Mode (Terminal 1)
From `workspace/neuroroute`:
```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m uvicorn neuroroute.main:create_app --factory --host 127.0.0.1 --port 8000
```
- Expected backend URL: `http://127.0.0.1:8000`
- Quick health check: `http://127.0.0.1:8000/api/health` (should report `"provider_mode": "mock"`).

## Step 3 — Start the Frontend Dev Server (Terminal 2)
From `workspace/neuroroute\frontend`:
```powershell
npm run dev
```
- Expected frontend URL: `http://127.0.0.1:5173` (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

## Step 4 — Run the Playwright E2E Acceptance Suite (Terminal 3)
From `workspace/neuroroute\frontend`:
```powershell
npm run test:e2e
```

## Expected Screenshots (`docs/screenshots/`)
When the suite passes, Playwright automatically writes 7 screenshots to `workspace/neuroroute/docs/screenshots/`:
1. `01_playground_graph.png` — Playground with React Flow execution graph
2. `02_node_detail.png` — Clicked execution-node detail panel
3. `03_forced_escalation_replay.png` — Forced-escalation replay graph & banner
4. `04_compare.png` — Compare page side-by-side graphs & savings summary
5. `05_evaluation.png` — Evaluation page (`MOCK | split=val` banner, SKIPPED badges, charts)
6. `06_error_state.png` — Deterministic HTTP 500 error state
7. `07_mobile_viewport.png` — Narrow mobile viewport (`390x844`)

None of these tests or screenshots access the test split, test gold answers, or LIVE providers.

# NeuroRoute — Submission Pack

> **LIVE FINAL TEST STATUS: `PENDING`**
> No live provider API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) were available in the offline build environment, and outbound access to `api.groq.com` and `generativelanguage.googleapis.com` is blocked by the sandbox allowlist. Consequently:
> - `config/policy.tuned.yaml` has **NOT** been created.
> - `results/freeze_manifest.json` has **NOT** been created.
> - `results/test_run_lock.json` has **NOT** been created.
> - The held-out `test` split has **NOT** been evaluated (`LIVE steps 0–4: NOT RUN`).
> - Tag `v1.0.0` has **NOT** been created.

---

## AI-Assisted Development & Technology Disclosure

- **AI-Assisted Development:** Parts of this codebase, test suite, and documentation were developed with AI coding assistance under human review and verification. All tests, linters, and builds were executed directly in the repository workspace.
- **Core Technologies:** Python 3.11, FastAPI, Pydantic v2, Uvicorn, SQLite/local hybrid dense+BM25 retrieval, Pillow, Matplotlib, Pytest, Ruff; React 18, TypeScript, Vite, React Flow (`@xyflow/react`), Vitest, Playwright.
- **Intended Live Providers (Not Yet Executed):** Groq and Google Gemini (configured in `config/models.yaml` with family separation and `PaidSpendGuard`).

---

## Included Artifacts

| Artifact | Path | Status |
|---|---|---|
| Master Specification (read-only) | `docs/SPEC.md` | Intact (`sha256: 7cbfebc6bf485c9b0267628781914cbf85e7ad748bd9cb89780463ebcdf09b8c`) |
| Architecture & Mermaid Diagrams | `docs/ARCHITECTURE.md` | Complete |
| Evaluation Methodology & Benchmarks | `docs/EVALUATION.md` | Complete (MOCK load test + overhead recorded; LIVE `PENDING`) |
| Requirements Traceability Matrix | `docs/REQUIREMENTS_MATRIX.md` | Complete (ASR cut = req (c) partially met; learner deferred) |
| Pitch Deck & 15 Judge Q&As | `docs/PITCH.md` | Complete |
| Compare Results (incl. Unfavourable Case) | `docs/COMPARE_RESULTS.md` | Complete (`MOCK SOFTWARE VERIFICATION ONLY`) |
| Engineering Decisions Log | `docs/DECISIONS.md` | Complete (Decisions 001–008 preserved) |
| Limitations & Classifier Honesty | `docs/LIMITATIONS.md` | Complete (no high-risk safety claim) |
| Demo Script & Replay Fallback | `docs/DEMO_SCRIPT.md` | Complete |
| Local Browser Acceptance Guide | `docs/LOCAL_BROWSER_ACCEPTANCE.md` | Complete (Chromium E2E `NOT RUN` in sandbox) |
| Video Recording Checklist | `submission/video_checklist.md` | Complete |
| README + Number Sync Checker | `README.md`, `scripts/check_readme_numbers.py` | Complete (MOCK banner + `PENDING` LIVE status verified) |
| Hardening Tests | `backend/tests/test_phase4_hardening.py` | Complete |
| MOCK Validation Report & Charts | `results/summary.json`, `results/tables.md`, `results/charts/*.png` | Complete (`MOCK SOFTWARE VERIFICATION ONLY`) |
| Live Policy / Freeze / Test Lock | `config/policy.tuned.yaml`, `results/freeze_manifest.json`, `results/test_run_lock.json` | **NOT CREATED (`PENDING` LIVE keys)** |

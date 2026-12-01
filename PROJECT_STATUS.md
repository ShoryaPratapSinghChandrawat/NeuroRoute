# NeuroRoute — Project Status

**Last Updated:** 2026-11-30  
**Canonical Branch:** `arena/79c17c80-neuroroute` (`ShoryaPratapSinghChandrawat/NeuroRoute`)  
**LIVE Status:** `NOT RUN` (`PENDING` verified OpenRouter + Gemini account audit and explicit LIVE approval gate)

## Completed & Verified (Offline / MOCK)
- **Phase 1–2:** Core router, hybrid KB retrieval (`zentara_kb`, `tau_kb=0.3157`), deterministic tools, adaptive DAG, escalation, verifier, cache (`phase2`).
- **Phase 3A:** Evaluation harness, graders, bootstrap CIs, 8 PNG charts, MOCK validation report (`phase3a`, `phase3a-evidence`).
- **Phase 3B:** React + TypeScript + Vite UI (Playground SSE, Compare, Evaluation, Components), Compare badge/CN-latency/MiniMap fixes, chart `N/A` labels.
- **Phase 4 Offline Hardening & Docs:** Failure-injection, prompt-injection `<<<UNTRUSTED_DATA>>>`, secrets scan, rate limits, protected `/api/eval/run`, `eval --resume-final <run_id>`, `make demo`, `README.md` + `check_readme_numbers.py`, `ARCHITECTURE.md`, `EVALUATION.md`, `REQUIREMENTS_MATRIX.md`, `PITCH.md`, `submission/SUBMISSION.md`, `LIVE_READINESS.md`.
- **OpenRouter Provider (`be500e0`):** `openrouter.py` (`https://openrouter.ai/api/v1`), registry distinction (`groq` / `openrouter` / `gemini`), provider-aware `smoke` (`--dry-run`, `--max-live-calls`, fail-before-generation), mocked HTTP tests.
- **M3 Windows Audit & Remediation (`antigravity/m3-audit-fixes`):**
  - Windows Python 3.11 `.venv` + `requirements.txt` (`pip check` clean), backend `pytest` (`110 passed`), `ruff check` clean, `check_readme_numbers.py` OK.
  - Frontend `npm ci`, Vitest (`8 passed`), `tsc --noEmit && vite build` clean, Playwright Chromium E2E (`6 passed`, MOCK mode, 7 screenshots captured locally).
  - Audit fixes: Gemini `x-goog-api-key` header auth, ledger-aware retries, vision cache key isolation, non-acceptance on failed/empty generation, full SSE & `QueryResponse` UI parity, strict-live eval enforcement, CRLF-safe freeze hashing + `preflight` `file_hashes` verification, and `tmp_path`-isolated dataset tests.

## Pending / Blocked (Requires Live Keys & User Console Verification)
- **Read-Only Provider Account Audits (OpenRouter & Gemini):** `NOT RUN` (no local `.env` or API keys configured).
- **M4–M7:** Approved `config/models.yaml` update -> LIVE smoke gate -> LIVE `val` tuning & freeze -> one-shot locked held-out `test`.

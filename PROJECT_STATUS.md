# NeuroRoute — Project Status

**Last Updated:** 2026-11-30  
**Canonical Branch:** `arena/79c17c80-neuroroute` (`ShoryaPratapSinghChandrawat/NeuroRoute`)  
**LIVE Status:** `NOT RUN` (`PENDING` verified OpenRouter + Gemini account audit and explicit LIVE approval gate)

## Completed & Verified (Offline / MOCK)
- **Phase 1–2:** Core router, hybrid KB retrieval (`zentara_kb`, `tau_kb=0.3157`), deterministic tools, adaptive DAG, escalation, verifier, cache (`phase2`).
- **Phase 3A:** Evaluation harness, graders, bootstrap CIs, 8 PNG charts, MOCK validation report (`phase3a`, `phase3a-evidence`).
- **Phase 3B:** React + TypeScript + Vite UI (Playground SSE, Compare, Evaluation, Components), Compare badge/CN-latency/MiniMap fixes, chart `N/A` labels.
- **Phase 4 Offline Hardening & Docs:** Failure-injection, prompt-injection `<<<UNTRUSTED_DATA>>>`, secrets scan, rate limits, protected `/api/eval/run`, `eval --resume-final <run_id>`, `make demo`, `README.md` + `check_readme_numbers.py`, `ARCHITECTURE.md`, `EVALUATION.md`, `REQUIREMENTS_MATRIX.md`, `PITCH.md`, `submission/SUBMISSION.md`, `LIVE_READINESS.md`.
- **OpenRouter Provider (`be500e0`):** `openrouter.py` (`https://openrouter.ai/api/v1`), registry distinction (`groq` / `openrouter` / `gemini`), provider-aware `smoke` (`--dry-run`, `--max-live-calls`, fail-before-generation), mocked HTTP tests (`102 passed`).

## Pending / Blocked (Requires Local Windows + Live Keys)
- **M2:** History-preserving canonical source consolidation at repository root on `arena/79c17c80-neuroroute`.
- **M3:** Local Windows read-only OpenRouter & Gemini account audit + Playwright Chromium E2E (`npm run test:e2e`).
- **M4–M7:** Approved `config/models.yaml` update -> LIVE smoke gate -> LIVE `val` tuning & freeze -> one-shot locked held-out `test`.

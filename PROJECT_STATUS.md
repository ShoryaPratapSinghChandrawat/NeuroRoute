# NeuroRoute — Project Status

**Last Updated:** 2026-12-01  
**Canonical Branch:** `arena/79c17c80-neuroroute` (`ShoryaPratapSinghChandrawat/NeuroRoute`)  
**Remediation Branch:** `antigravity/m3-remediation` (branched from `antigravity/m3-audit-fixes` @ `e147cef585c796c58d4670e0309d6bc80ff0e25e`)  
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
- **M3 Second Remediation Round (`antigravity/m3-remediation`, resolving `NR-CODEX-001`..`NR-CODEX-007`):**
  - `NR-CODEX-001` (`eval/run_eval.py`, `eval/report.py`, `eval/preflight.py`, `cli.py`): Added dedicated `run_final_test_eval(...)` wired directly to `eval --split test --final` (supporting `--dry-run`, `--require-complete`, `--max-live-calls`, `--resume-final`), isolated from validation/calibration/oracle helpers, with incremental completion persistence and lock completion gating.
  - `NR-CODEX-002` (`eval/freeze.py`, `eval/preflight.py`): Replaced fail-open git checks with `FreezeIntegrityError` handling across missing/failing/timed-out/corrupt `git status` and `rev-parse`, plus structured JSON/lock/clean-tree preflight errors.
  - `NR-CODEX-003` (`eval/preflight.py`): Added strict `FreezeManifest` (Pydantic `extra="forbid"`, `strict=True`) and `validate_freeze_manifest` enforcing all 10 fields, types, schema version, mode, commit, `dataset_version`, `test_group_hash`, `models`, `retrieval`, full `file_hashes`, and recomputed `manifest_hash`.
  - `NR-CODEX-004` (`core/config.py`, `providers/base.py`, `providers/openrouter.py`, `providers/registry.py`): Enforced per-request conservative upper-bound USD estimation (`compute_max_request_cost_usd`), blocked `unknown` billing & missing USD pricing bounds, retained reserved spend on dispatched calls missing actual cost or failing/cancelled mid-flight, tripped breach state on actual overrun, and added guarded `ProviderRegistry.stream_generate` + fail-closed `OpenRouterProvider.stream_generate`.
  - `NR-CODEX-005` (`baselines/fixed.py`, `baselines/static_rules.py`): Rejected failed, exception, empty, and whitespace-only baseline generations cleanly with `abstained=True` (`decision="abstain"`, `abstention_reason="below_tau_abstain"`, `score=0.0`) without invoking the verifier (while preserving `strict_live`/policy error propagation).
  - `NR-CODEX-006` (`baselines/fixed.py`, `baselines/static_rules.py`, `api/sse.py`, `main.py`): Replaced post-hoc baseline replay with real-time `plan_created`/`node_started`/`node_finished`/`finished` emissions, bounded `asyncio.Queue(maxsize=256)`, and disconnect-driven producer task cancellation.
  - `NR-CODEX-007` (`providers/registry.py`, `cli.py`): Updated `health_models()` with structured `verifier_status` separating mock vs live readiness and enforcing strict live `independent_verifier_available` (keys, verified accessibility, verified eligible billing, and independent families).
  - Offline verification on `antigravity/m3-remediation`: backend `pytest` (`139 passed`), `ruff check backend scripts` clean, `scripts/check_readme_numbers.py` OK, frontend Vitest (`8 passed`), `tsc --noEmit && vite build` clean, Playwright Chromium E2E (`6 passed`, MOCK mode).

## Pending / Blocked (Requires Live Keys & User Console Verification)
- **Read-Only Provider Account Audits (OpenRouter & Gemini):** `NOT RUN` (no local `.env` or API keys configured).
- **M4–M7:** Approved `config/models.yaml` update -> LIVE smoke gate -> LIVE `val` tuning & freeze -> one-shot locked held-out `test`.

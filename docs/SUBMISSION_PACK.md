# NeuroRoute — Phase 4 Submission Pack

> **LIVE FINAL TEST STATUS: `PENDING`**
> No live provider API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) were available in the offline build environment, and outbound access to `api.groq.com` and `generativelanguage.googleapis.com` is blocked by the sandbox allowlist. Consequently:
> - `config/policy.tuned.yaml` has **NOT** been created.
> - `results/freeze_manifest.json` has **NOT** been created.
> - `results/test_run_lock.json` has **NOT** been created.
> - The held-out `test` split has **NOT** been evaluated (`LIVE steps 0–4: NOT RUN`).

---

## Included Artifacts

| Artifact | Path | Status |
|---|---|---|
| Master Specification (read-only) | `docs/SPEC.md` | Intact (`sha256: 7cbfebc6bf485c9b0267628781914cbf85e7ad748bd9cb89780463ebcdf09b8c`) |
| Engineering Decisions Log | `docs/DECISIONS.md` | Complete (Decisions 001–008 preserved) |
| Limitations & Classifier Honesty | `docs/LIMITATIONS.md` | Complete (no high-risk safety claim) |
| Demo Script & Replay Fallback | `docs/DEMO_SCRIPT.md` | Complete |
| Local Browser Acceptance Guide | `docs/LOCAL_BROWSER_ACCEPTANCE.md` | Complete (Chromium E2E `NOT RUN` in sandbox) |
| README + Number Sync Checker | `README.md`, `scripts/check_readme_numbers.py` | Complete (MOCK banner + `PENDING` LIVE status verified) |
| Hardening Tests (Tasks 1b–1e) | `backend/tests/test_phase4_hardening.py` | Complete (4/4 passing) |
| MOCK Validation Report & Charts | `results/summary.json`, `results/tables.md`, `results/charts/*.png` | Complete (`MOCK SOFTWARE VERIFICATION ONLY`) |
| Replay Artifact | `results/forced_escalation_replay.json` | Complete |
| Live Policy / Freeze / Test Lock | `config/policy.tuned.yaml`, `results/freeze_manifest.json`, `results/test_run_lock.json` | **NOT CREATED (`PENDING` LIVE keys)** |

---

## How to Complete the Pending LIVE Final Test (Outside Sandbox)

1. Export `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env` or your shell.
2. Run `PYTHONPATH=backend .venv/bin/python -m neuroroute.cli smoke` to verify live connectivity.
3. Run live validation tuning on `split=val` to generate `config/policy.tuned.yaml`.
4. Freeze the configuration into `results/freeze_manifest.json` and run `preflight --live`.
5. Execute the one-shot locked held-out `test` split evaluation (`results/test_run_lock.json`) and regenerate `results/` + `README.md`.

# AGENTS.md — NeuroRoute Reviewer & Contributor Guide

## Roles & Boundaries
- **Primary Implementation Agent:** Owns source-code implementation, milestone planning, commits, and pushes to the canonical branch (`arena/79c17c80-neuroroute`).
- **Antigravity (Local Windows):** Handles local Windows integration, local `.env` account audits, Playwright Chromium E2E runs, and approved bug fixes.
- **Codex (Independent Reviewer):** Reviews milestone diffs and reports concrete defects. Must **not** independently rewrite the architecture or make unapproved changes.

## Protected Areas (Never Modify Without Explicit Approval)
1. `docs/SPEC.md` — Read-only Master Specification (`sha256: 7cbfebc6bf485c9b0267628781914cbf85e7ad748bd9cb89780463ebcdf09b8c`).
2. `docs/DECISIONS.md` — Append-only (preserve Decisions 001–008).
3. `backend/data/eval/dataset.jsonl` & `dataset_meta.json` — Frozen evaluation dataset (`test_group_hash: b5a09e028b15bd5f`). Never tune thresholds against `split=test`.
4. `config/models.yaml` — Do not activate candidate models or mark `billing: free` without verified console/account pricing evidence.
5. `PaidSpendGuard` & `ProviderCallLedger` — Never weaken billing blocks or live call caps.
6. Security — Never log/print API keys; never leak separate `reasoning` fields into user-facing answers.

## Intentional Limitations (Do Not Flag as Bugs)
- **Risk classifier** is a deterministic keyword heuristic, NOT a safety system (no high-risk safety claim).
- **ASR modality** is intentionally cut (requirement (c) is partially met; Vision is implemented).
- **Learned router (`adaptive_trained`) & self-consistency** are intentionally deferred.
- **MOCK validation numbers (`split=val`, `n=32`)** are software verification only, NOT evidence of real LLM performance.

## Mandatory Reviewer Finding Format
Every reviewer finding from Codex or Antigravity **must** include:
1. **File & line**
2. **Reproduction scenario**
3. **Expected behavior**
4. **Actual behavior**
5. **Severity** (`critical` / `high` / `medium` / `low`)
6. **Supporting test or evidence**

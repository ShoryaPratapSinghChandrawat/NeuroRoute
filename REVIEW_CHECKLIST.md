# NeuroRoute — Milestone Review Checklist

Use this checklist when reviewing any milestone PR or commit:

- [ ] **Protected files untouched:** `docs/SPEC.md` (`sha256` unchanged), `backend/data/eval/dataset.jsonl` & `dataset_meta.json` unchanged, `docs/DECISIONS.md` append-only.
- [ ] **No unverified LIVE claims:** MOCK results carry the `MOCK SOFTWARE VERIFICATION ONLY` banner; no `billing: free` without console evidence; LIVE status accurately stated.
- [ ] **Security & privacy:** No API keys logged/printed; retrieved chunks wrapped in `<<<UNTRUSTED_DATA>>>`; separate `reasoning` fields never leaked into user-facing answers.
- [ ] **Spend & lock guards intact:** `PaidSpendGuard` blocks `unknown`/`paid` by default; `ProviderCallLedger` enforces call caps; `eval --resume-final` cannot bypass `--final` or `preflight`.
- [ ] **Tests & lint green:**
  - `PYTHONPATH=backend .venv/bin/pytest -q` (all existing + new tests pass)
  - `PYTHONPATH=backend .venv/bin/python -m ruff check backend scripts` (`All checks passed!`)
  - `cd frontend && npm test && npm run build` (0 TS errors)
  - `PYTHONPATH=backend .venv/bin/python scripts/check_readme_numbers.py` (`OK`)
- [ ] **Clean working tree:** `git status --short` is empty after running tests (no tracked fixture pollution).
- [ ] **Reviewer findings format:** Every reported issue includes File & line, Reproduction scenario, Expected behavior, Actual behavior, Severity, and Supporting test/evidence.

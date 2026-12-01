# NeuroRoute Known Limitations & Honesty Disclosures

## 1. Domain-Risk Classifier (`router/features.py`, Decision 007)
- **Keyword heuristic, not a safety system:** The current domain-risk classifier is a deterministic keyword heuristic. It is **not** a production safety classifier, and **no claim of high-risk safety may appear in `README.md` or the demo UI**.
- **In-sample vs. held-out evidence:**
  - TRAIN high-risk recall (`10/10`) and pre-registered probe recall (`15/15`) are **in-sample** because the keyword expansion (`acf2425`) was written after the probes failed.
  - Validation Category E (`0/4` estimated `high`) is the **only held-out estimate** (`n=4`, wide confidence interval), showing that indirect high-risk phrasing is missed by keyword matching.
- **Low → medium items (`train: C_016`, `val: D_013`):** Both were already estimated `medium` before commit `acf2425` (measured cost delta from `acf2425` = `0.000 CU`; `0` non-high items upshifted to `high`). Commit `acf2425` had **no validation effect**; validation aggregates were identical before and after.
- **Phase 4 Backlog Item:** Perform systematic classifier error analysis on `train+val` using general domain-risk rules only; label all validation metrics as **development numbers**; keep the test split completely untouched until the single final Phase 4 evaluation.

## 2. Dataset Grouping & Overlap Disclosures
- **Canonical development query overlap:** Test item `A_001` duplicates the canonical development query (`"capital of Japan"`) used in planner tests and pre-registered probe control 11.
- **Grouping structure:** No same-fact paraphrase pairs exist in any category. Categories A/B/D/E/F use adjacent index-parity pairs (`<cat>_family_<idx//2>`), and Category C uses KB topic families (`kb_family_*`). This is leakage-safe (no paraphrase leakage) but coarse (`76` total groups, `16` in validation), producing wide group-bootstrap confidence intervals.

## 3. MOCK Evaluation Results & Cache Replay
- All Phase 3A numbers are from `MockProvider` (`MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE`).
- `results/tables.md` came from a warm-cache replay; wall-clock latency is not meaningful (cache-neutral latency is the primary reported latency metric).
- On MOCK validation, `adaptive_cold` misses all three Section 8 targets vs `fixed_max` (B4), tuning yields `no_feasible_policy` (`adaptive_tuned: SKIPPED`), and Category A accuracy (`2/6`) reflects low-risk AX acceptance without a verifier.

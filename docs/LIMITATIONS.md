# NeuroRoute Known Limitations & Honesty Disclosures

## 1. Domain-Risk Classifier (`router/features.py`, Decision 007)
- **Keyword heuristic, not a safety system:** The current domain-risk classifier is a deterministic keyword heuristic. It is **not** a production safety classifier, and **no claim of high-risk safety may appear in `README.md` or the demo UI**.
- **In-sample vs. held-out evidence:**
  - TRAIN high-risk recall (`10/10`) and pre-registered probe recall (`15/15`) are **in-sample** because the keyword expansion (`acf2425`) was written after the probes failed.
  - Validation Category E (`0/4` estimated `high`) is the **only held-out estimate** (`n=4`, wide confidence interval), showing that indirect high-risk phrasing is missed by keyword matching.
- **Over-flagging (`low -> medium` upshifts):** 1 item in TRAIN (`n=83`) and 1 item in VAL (`n=32`) were upshifted from dataset `low` to estimated `medium` (cost impact: routes to `M` + verifier `V` rather than `S`, adding ~`+0.15` to `+0.22` CU per upshifted item; `0` non-high items were upshifted to `high`).
- **Phase 4 Backlog Item:** Perform systematic classifier error analysis on `train+val` using general domain-risk rules only; label all validation metrics as **development numbers**; keep the test split completely untouched until the single final Phase 4 evaluation.

## 2. MOCK Evaluation Results
- All Phase 3A numbers are from `MockProvider` (`MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE`).
- On MOCK validation, `adaptive_cold` misses all three Section 8 targets vs `fixed_max` (B4), tuning yields `no_feasible_policy` (`adaptive_tuned: SKIPPED`), and Category A accuracy (`2/6`) reflects low-risk AX acceptance without a verifier.

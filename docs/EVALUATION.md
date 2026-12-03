# NeuroRoute Evaluation Methodology & Results

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**
> **LIVE FINAL TEST STATUS: `PENDING`** (held-out `test` split has NOT been evaluated; `config/policy.tuned.yaml`, `results/freeze_manifest.json`, and `results/test_run_lock.json` have NOT been created).

---

## 1. Dataset & Splits

- **Structure:** 6 categories (`A` Simple Factual, `B` Tool/Math, `C` Multi-step/Reasoning, `D` Private KB Grounded, `E` Unanswerable/Abstention, `F` High-Risk/Policy).
- **Splits:** `val` (`n=32`, used for software verification and future live policy tuning) and held-out `test` (strictly untouched; locked for one-shot final live evaluation).
- **Grouping:** Paired group-level bootstrap uses 16 independent groups on `val` (index-parity grouping; see `docs/LIMITATIONS.md`).

## 2. Graders & Provenance

- Deterministic rule/regex/numeric graders in `backend/neuroroute/eval/graders.py` verify factual answers, numeric tolerances, KB grounding, and abstention correctness.
- Every run records `provider_mode`, `resolved_model_id`, `resolved_model_family`, `billing`, `cache_hit`, `original_inference_latency_ms`, and `node_wall_clock_ms`.

## 3. Baselines

- `fixed_small`, `fixed_medium`, `fixed_large`, `fixed_max` (B4 — always large + verifier), `static_rules`, `no_escalation` (ablation), `adaptive_cold` (cold-start heuristic policy), `adaptive_tuned` (SKIPPED offline), `adaptive_trained` (DEFERRED).

## 4. Section 8 Metric Definitions

- **Behavioural Accuracy:** Fraction of queries where the system either answers correctly (for answerable queries) or abstains appropriately (for unanswerable queries), with 95% group-level bootstrap CIs.
- **Coverage / Selective Accuracy / Selective Risk:** Fraction answered, accuracy among answered, and error rate among answered.
- **Abstention Precision & Recall:** Precision/recall of `ABSTAIN` decisions against unanswerable gold items (reported as `N/A` when 0 abstentions occur).
- **Verifier Catch Rate & False Alarm Rate:** Fraction of incorrect drafts caught by the verifier vs correct drafts falsely flagged.
- **Cost Units & Routing Efficiency:** Relative cost units (`CU`) and `behavioural_accuracy / mean_cost_units`.
- **Cache-Neutral Latency vs Wall-Clock:** `accumulated_attempt_latency_ms` sums `original_inference_latency_ms` across attempts so cache hits do not distort latency comparisons; wall-clock latency is reported separately.
- **Calibration (ECE & Brier):** Computed excluding abstentions, reporting `(nonempty_bins / abstentions_excluded)`.

## 5. Freeze & Lock Lifecycle

1. Tune policy on `split=val` -> `config/policy.tuned.yaml`.
2. Generate `results/freeze_manifest.json` hashing config, prompts, KB index, and dataset.
3. Run `neuroroute.cli preflight --live` to verify manifest, keys, family separation, and call cap.
4. Run one-shot held-out `test` evaluation guarded by `results/test_run_lock.json` (cannot be re-run without explicit `--resume-final` for interrupted runs).

## 6. MOCK-Mode Performance Benchmarks (Item 3)

### Task 1a — Concurrent Load Test (MOCK)
- **Setup:** 30 concurrent `POST /api/query` (`mode=adaptive`) requests via `httpx.AsyncClient` + `ASGITransport` against `create_app()` in MOCK mode.
- **Result:** `n=30`, `errors=0`, total wall time `0.157 s`, mean `92.09 ms`, p50 `108.34 ms`, **p95 `117.62 ms`**, max `119.34 ms`.

### Task 2b — Adaptive Routing Overhead (Estimator + Planner, Excluding Model Calls)
- **Setup:** 100 iterations of `complexity.estimate(query, config=cfg)` + `planner.plan(est, req, cfg)` across canonical queries.
- **Result:** mean `0.051 ms`, p50 `0.048 ms`, **p95 `0.075 ms`**, max `0.170 ms` — **well under the 50 ms target (`under_50ms=True`)**.

## 7. Threats to Validity & MOCK vs LIVE Status

- **MOCK vs LIVE:** All current numbers in `results/summary.json` (`split=val`, `n=32`) are **MOCK SOFTWARE VERIFICATION ONLY** and must not be cited as real LLM performance.
- **Classifier Honesty:** Keyword heuristic classifier is not a safety system; no claim of high-risk safety is made.
- **Live Status:** `PENDING` (requires `GROQ_API_KEY` and `GEMINI_API_KEY`).

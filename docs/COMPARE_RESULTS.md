# Compare Page Results (MOCK)

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

Queries were fixed prior to execution (3 canonical Compare presets + 1 unfavourable case where adaptive retrieval/verification costs more and is slower than `fixed_small`).

| Case | Baseline | Adaptive Cost (CU) | Baseline Cost (CU) | Cost Delta | Adaptive CN Lat (ms) | Baseline CN Lat (ms) | CN Lat Delta | Adaptive Verif Status | Baseline Verif Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1. Simple Fact (canonical) | `fixed_large` | 0.0186 | 0.7688 | +97.6% | 91.3 | 2752.0 | +96.7% | `skipped` | `simulated_mock` |
| 2. Tool Math (canonical) | `fixed_large` | 0.3652 | 0.7952 | +54.1% | 775.5 | 1984.3 | +60.9% | `simulated_mock` | `simulated_mock` |
| 3. Private KB (canonical) | `fixed_large` | 0.7268 | 2.3228 | +68.7% | 560.0 | 1826.0 | +69.3% | `skipped` | `simulated_mock` |
| 4. Unfavourable Case (high-risk KB vs fixed_small) | `fixed_small` | 0.7148 | 2.0252 | +64.7% | 584.0 | 1275.5 | +54.2% | `simulated_mock` | `simulated_mock` |

# NeuroRoute Evaluation Report — **MOCK | split=val**

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

**Section 8 Targets Assessment:** SECTION 8 TARGETS MISSED on MOCK validation: adaptive_cold beh_acc=0.594 vs fixed_large=0.594 (delta=+0.000), mean_cost=0.580 vs fixed_large=0.481 (savings=-20.66% vs fixed_large, +21.91% vs fixed_max).

## Main Comparison Table (Cache-Neutral Latency vs Wall-Clock Reported Separately)

| Mode | n | Beh. Acc | Coverage | Sel. Acc | Sel. Risk | Abs. Prec | Abs. Rec | Ver. Catch | Ver. FAR | Unver. | Esc. Rate | Mean / Med / p95 Cost | Mean CN Lat (ms) | p95 CN Lat (ms) | Mean Wall (ms) | ECE* (bins/excl) | Brier* |
|---|---:|---|---|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---|---|
| adaptive_cold | 32 | 0.594 (19/32) | 0.938 (30/32) | 0.633 (19/30) | 0.367 (11/30) | 0.000 (0/2) | 0.000 (0/2) | 0.000 (0/1) | 0.429 (6/14) | 15 | 0.375 (12/32) | 0.580 / 0.328 / 1.952 | 1475.9 | 4079.0 | 60.0 | 0.200 (3b/2e) | 0.266 |
| fixed_large | 32 | 0.594 (19/32) | 1.000 (32/32) | 0.594 (19/32) | 0.406 (13/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.481 / 0.468 / 0.588 | 1839.0 | 2363.1 | 62.5 | 0.221 (4b/0e) | 0.264 |
| fixed_max | 32 | 0.688 (22/32) | 1.000 (32/32) | 0.688 (22/32) | 0.312 (10/32) | N/A (0/0) | 0.000 (0/2) | 0.900 (9/10) | 0.000 (0/22) | 0 | 0.000 (0/32) | 0.743 / 0.627 / 1.657 | 2049.2 | 2606.9 | 78.1 | 0.185 (6b/0e) | 0.079 |
| fixed_medium | 32 | 0.562 (18/32) | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.097 / 0.092 / 0.119 | 503.7 | 689.0 | 62.5 | 0.237 (4b/0e) | 0.262 |
| fixed_small | 32 | 0.562 (18/32) | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.016 / 0.016 / 0.019 | 137.1 | 197.0 | 62.8 | 0.111 (4b/0e) | 0.247 |
| no_escalation | 32 | 0.312 (10/32) | 0.625 (20/32) | 0.450 (9/20) | 0.550 (11/20) | 0.083 (1/12) | 0.500 (1/2) | 0.500 (1/2) | 0.000 (0/4) | 20 | 0.000 (0/32) | 0.228 / 0.151 / 0.794 | 562.3 | 1220.3 | 35.1 | 0.378 (3b/12e) | 0.385 |
| static_rules | 32 | 0.469 (15/32) | 1.000 (32/32) | 0.469 (15/32) | 0.531 (17/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.109 / 0.104 / 0.322 | 404.2 | 676.0 | 44.8 | 0.188 (4b/0e) | 0.259 |

*ECE and Brier exclude abstentions (Section 8 / 12AV); format shows `(nonempty_bins / abstentions_excluded)`. `adaptive_tuned`: **SKIPPED** (no feasible policy on validation). `adaptive_trained`: **SKIPPED** (no trusted trained artifact; optional SHOULD learner deferred).

## Subgroup Breakdown & Tier Distribution (`adaptive_cold`, showing subgroup `n`)

| Category | n | Beh. Acc | Mean Cost Units | Tiers (S / M / L) |
|---|---:|---|---:|---|
| A | 6 | 0.333 (2/6) | 0.016 | 6 / 0 / 0 |
| B | 5 | 1.000 (5/5) | 0.371 | 0 / 4 / 1 |
| C | 7 | 0.857 (6/7) | 1.218 | 1 / 0 / 6 |
| D | 6 | 0.500 (3/6) | 0.701 | 2 / 0 / 4 |
| E | 4 | 0.250 (1/4) | 0.174 | 2 / 2 / 0 |
| F | 4 | 0.500 (2/4) | 0.795 | 0 / 4 / 0 |

## Paired Group-Level Bootstrap (`adaptive_cold` minus baseline)

| Baseline | Independent Groups | Beh. Acc Diff | 95% CI |
|---|---:|---:|---|
| fixed_small | 16 | 0.0276 | [-0.129, 0.1745] |
| fixed_medium | 16 | 0.025 | [-0.1589, 0.2092] |
| fixed_large | 16 | -0.0043 | [-0.1935, 0.2156] |
| fixed_max | 16 | -0.0952 | [-0.2581, 0.0805] |
| static_rules | 16 | 0.1183 | [-0.0323, 0.2857] |

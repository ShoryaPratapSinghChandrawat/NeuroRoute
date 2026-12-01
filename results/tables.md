# NeuroRoute Evaluation Report — **MOCK | split=val**

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

## Main Comparison Table (Cache-Neutral Latency vs Wall-Clock Reported Separately)

| Mode | n | Beh. Acc | Coverage | Sel. Acc | Sel. Risk | Abs. Prec | Abs. Rec | Mean Cost | Mean CN Lat (ms) | p95 CN Lat (ms) | Mean Wall (ms) | ECE* | Brier* |
|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---|
| adaptive_cold | 32 | 0.625 (20/32) | 0.906 (29/32) | 0.655 (19/29) | 0.345 (10/29) | 0.333 (1/3) | 0.333 (1/3) | 0.480 | 1139.7 | 3121.4 | 57.5 | 0.215 | 0.252 |
| adaptive_tuned | 32 | 0.625 (20/32) | 0.906 (29/32) | 0.655 (19/29) | 0.345 (10/29) | 0.333 (1/3) | 0.333 (1/3) | 0.480 | 1139.8 | 3121.8 | 60.8 | 0.215 | 0.252 |
| fixed_large | 32 | 0.812 (26/32) | 1.000 (32/32) | 0.812 (26/32) | 0.188 (6/32) | N/A (0/0) | 0.000 (0/3) | 0.479 | 1695.0 | 2373.6 | 84.4 | 0.100 | 0.147 |
| fixed_max | 32 | 0.812 (26/32) | 1.000 (32/32) | 0.812 (26/32) | 0.188 (6/32) | N/A (0/0) | 0.000 (0/3) | 0.717 | 1896.8 | 2648.8 | 99.9 | 0.203 | 0.050 |
| fixed_medium | 32 | 0.594 (19/32) | 1.000 (32/32) | 0.594 (19/32) | 0.406 (13/32) | N/A (0/0) | 0.000 (0/3) | 0.100 | 478.7 | 676.1 | 84.5 | 0.200 | 0.253 |
| fixed_small | 32 | 0.500 (16/32) | 1.000 (32/32) | 0.500 (16/32) | 0.500 (16/32) | N/A (0/0) | 0.000 (0/3) | 0.017 | 144.2 | 185.8 | 88.3 | 0.052 | 0.256 |
| no_escalation | 32 | 0.438 (14/32) | 0.719 (23/32) | 0.565 (13/23) | 0.435 (10/23) | 0.111 (1/9) | 0.333 (1/3) | 0.273 | 631.5 | 1378.8 | 51.2 | 0.261 | 0.311 |
| static_rules | 32 | 0.500 (16/32) | 1.000 (32/32) | 0.500 (16/32) | 0.500 (16/32) | N/A (0/0) | 0.000 (0/3) | 0.131 | 450.2 | 690.0 | 62.8 | 0.172 | 0.277 |

*ECE and Brier exclude abstentions (Section 8 / 12AV). `adaptive_trained`: **SKIPPED** (no trusted trained artifact; optional SHOULD learner deferred).

## Subgroup Breakdown (`adaptive_cold`, showing subgroup `n`)

| Category | n | Beh. Acc | Mean Cost Units |
|---|---:|---|---:|
| A | 6 | 0.333 (2/6) | 0.016 |
| B | 5 | 1.000 (5/5) | 0.352 |
| C | 7 | 0.857 (6/7) | 1.067 |
| D | 6 | 0.667 (4/6) | 0.215 |
| E | 4 | 0.250 (1/4) | 0.387 |
| F | 4 | 0.500 (2/4) | 0.801 |

## Paired Group-Level Bootstrap (`adaptive_cold` - `fixed_max`)
- Independent groups: `32`
- Behavioural accuracy diff: `-0.1961` (95% CI: `[-0.4062, 0.0312]`)

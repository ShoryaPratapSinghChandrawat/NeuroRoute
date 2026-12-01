# NeuroRoute Evaluation Report — **MOCK | split=val**

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

## Main Comparison Table (Cache-Neutral Latency vs Wall-Clock Reported Separately)

| Mode | n | Beh. Acc | Coverage | Sel. Acc | Sel. Risk | Abs. Prec | Abs. Rec | Mean Cost | Mean CN Lat (ms) | p95 CN Lat (ms) | Mean Wall (ms) | ECE* | Brier* |
|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|---|---|
| adaptive_cold | 32 | 0.594 (19/32) | 0.938 (30/32) | 0.633 (19/30) | 0.367 (11/30) | 0.000 (0/2) | 0.000 (0/2) | 0.580 | 1475.9 | 4079.0 | 60.0 | 0.200 | 0.266 |
| fixed_large | 32 | 0.594 (19/32) | 1.000 (32/32) | 0.594 (19/32) | 0.406 (13/32) | N/A (0/0) | 0.000 (0/2) | 0.481 | 1839.0 | 2363.1 | 62.5 | 0.221 | 0.264 |
| fixed_max | 32 | 0.688 (22/32) | 1.000 (32/32) | 0.688 (22/32) | 0.312 (10/32) | N/A (0/0) | 0.000 (0/2) | 0.743 | 2049.2 | 2606.9 | 78.1 | 0.185 | 0.079 |
| fixed_medium | 32 | 0.562 (18/32) | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | 0.097 | 503.7 | 689.0 | 62.5 | 0.237 | 0.262 |
| fixed_small | 32 | 0.562 (18/32) | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | 0.016 | 137.1 | 197.0 | 62.8 | 0.111 | 0.247 |
| no_escalation | 32 | 0.312 (10/32) | 0.625 (20/32) | 0.450 (9/20) | 0.550 (11/20) | 0.083 (1/12) | 0.500 (1/2) | 0.228 | 562.3 | 1220.3 | 35.1 | 0.378 | 0.385 |
| static_rules | 32 | 0.469 (15/32) | 1.000 (32/32) | 0.469 (15/32) | 0.531 (17/32) | N/A (0/0) | 0.000 (0/2) | 0.109 | 404.2 | 676.0 | 44.8 | 0.188 | 0.259 |

*ECE and Brier exclude abstentions (Section 8 / 12AV). `adaptive_trained`: **SKIPPED** (no trusted trained artifact; optional SHOULD learner deferred).

## Subgroup Breakdown (`adaptive_cold`, showing subgroup `n`)

| Category | n | Beh. Acc | Mean Cost Units |
|---|---:|---|---:|
| A | 6 | 0.333 (2/6) | 0.016 |
| B | 5 | 1.000 (5/5) | 0.371 |
| C | 7 | 0.857 (6/7) | 1.218 |
| D | 6 | 0.500 (3/6) | 0.701 |
| E | 4 | 0.250 (1/4) | 0.174 |
| F | 4 | 0.500 (2/4) | 0.795 |

## Paired Group-Level Bootstrap (`adaptive_cold` - `fixed_max`)
- Independent groups: `16`
- Behavioural accuracy diff: `-0.0952` (95% CI: `[-0.2581, 0.0805]`)

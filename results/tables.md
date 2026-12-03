# NeuroRoute Evaluation Report — **MOCK | split=val**

> **MOCK SOFTWARE VERIFICATION ONLY — NOT EVIDENCE OF REAL MODEL PERFORMANCE**

*Provenance: generated from a `mock` validation run (`split=val`, `n=32`). Routing Efficiency = `behavioural_accuracy / mean_cost_units`.*

**Section 8 Targets Assessment (vs `fixed_max` / B4):** vs `fixed_max` (B4): Target 1 (within 2pp acc)=MISSED (-9.37pp), Target 2 (>=40% cost savings)=MISSED (+21.91%), Target 3 (>=30% latency savings)=MISSED (+27.96%).

- **Section 8 Target 1 (Accuracy vs B4 `fixed_max`, SPEC Section 8):** within 2 percentage points of `fixed_max` — measured `0.594` vs `0.688` (`-9.37pp`) → **MISSED**.
- **Section 8 Target 2 (Cost savings vs B4 `fixed_max`):** >= 40% cost reduction vs `fixed_max` — measured `+21.91%` (vs `fixed_large`: `-20.66%`) → **MISSED**.
- **Section 8 Target 3 (Latency reduction vs B4 `fixed_max`):** >= 30% mean cache-neutral latency reduction vs `fixed_max` — measured `1475.8ms` vs `2048.7ms` (`+27.96%`) → **MISSED**.

## Main Comparison Table (Cache-Neutral Latency vs Wall-Clock Reported Separately)

| Mode | n | Beh. Acc (95% CI) | Coverage | Sel. Acc | Sel. Risk | Abs. Prec | Abs. Rec | Ver. Catch | Ver. FAR | Unver. | Esc. Rate | Mean / Med / p95 Cost | Routing Eff. | Mean / Med / p95 CN Lat (ms) | Mean Wall (ms) | ECE* (95% CI, bins/excl) | Brier* (95% CI) |
|---|---:|---|---|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---|---|
| adaptive_cold | 32 | 0.594 (19/32) [0.44,0.75] | 0.938 (30/32) | 0.633 (19/30) | 0.367 (11/30) | 0.000 (0/2) | 0.000 (0/2) | 0.000 (0/1) | 0.429 (6/14) | 15 | 0.375 (12/32) | 0.580 / 0.328 / 1.952 | 1.024 | 1475.8 / 1000.5 / 4078.5 | 22.5 | 0.200 ([0.06,0.35], 3b/2e) | 0.266 ([0.16,0.36]) |
| fixed_large | 32 | 0.594 (19/32) [0.41,0.77] | 1.000 (32/32) | 0.594 (19/32) | 0.406 (13/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.481 / 0.468 / 0.588 | 1.236 | 1839.0 / 1812.2 / 2363.1 | 0.7 | 0.221 ([0.15,0.40], 4b/0e) | 0.264 ([0.17,0.37]) |
| fixed_max | 32 | 0.688 (22/32) [0.50,0.85] | 1.000 (32/32) | 0.688 (22/32) | 0.312 (10/32) | N/A (0/0) | 0.000 (0/2) | 0.900 (9/10) | 0.000 (0/22) | 0 | 0.000 (0/32) | 0.743 / 0.627 / 1.657 | 0.926 | 2048.7 / 2038.0 / 2606.0 | 2.5 | 0.185 ([0.13,0.26], 6b/0e) | 0.079 ([0.04,0.12]) |
| fixed_medium | 32 | 0.562 (18/32) [0.41,0.71] | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.097 / 0.092 / 0.119 | 5.812 | 503.7 / 480.1 / 689.0 | 0.7 | 0.237 ([0.15,0.37], 4b/0e) | 0.262 ([0.21,0.31]) |
| fixed_small | 32 | 0.562 (18/32) [0.35,0.75] | 1.000 (32/32) | 0.562 (18/32) | 0.438 (14/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.016 / 0.016 / 0.019 | 35.197 | 137.1 / 130.9 / 197.0 | 0.7 | 0.111 ([0.07,0.31], 4b/0e) | 0.247 ([0.21,0.28]) |
| no_escalation | 32 | 0.312 (10/32) [0.15,0.50] | 0.625 (20/32) | 0.450 (9/20) | 0.550 (11/20) | 0.083 (1/12) | 0.500 (1/2) | 0.500 (1/2) | 0.000 (0/4) | 20 | 0.000 (0/32) | 0.228 / 0.151 / 0.794 | 1.371 | 562.3 / 651.4 / 1220.3 | 14.0 | 0.378 ([0.17,0.61], 3b/12e) | 0.385 ([0.25,0.53]) |
| static_rules | 32 | 0.469 (15/32) [0.28,0.68] | 1.000 (32/32) | 0.469 (15/32) | 0.531 (17/32) | N/A (0/0) | 0.000 (0/2) | N/A (0/0) | N/A (0/0) | 32 | 0.000 (0/32) | 0.109 / 0.104 / 0.322 | 4.305 | 404.1 / 407.0 / 675.8 | 1.0 | 0.188 ([0.09,0.38], 4b/0e) | 0.259 ([0.21,0.31]) |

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

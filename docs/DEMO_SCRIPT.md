# NeuroRoute Demo Script

> **Note:** In offline/MOCK mode, responses come from the deterministic `MockProvider` (`MOCK SOFTWARE VERIFICATION ONLY`). Do not present MOCK metrics as real model performance, and make no claim of high-risk safety.

## 1. Pre-Demo Setup

```bash
make demo
# Terminal 1:
make dev
# Terminal 2:
cd frontend && npm run dev
```

Open `http://127.0.0.1:5173` in a browser. Confirm the top status pill shows `MOCK` (or `LIVE` if live keys are configured).

## 2. Walkthrough (4–5 Minutes)

### Step A — Playground (`/`)
1. Run a **Tier-S / Simple** query (e.g., `"What is the capital of France?"`) and point out the live SSE trace (`classify` -> `route` -> `generate`) and low cost units.
2. Run a **KB Grounded** query (`"What is the refund window for the Zentara Pro plan?"`) and highlight:
   - Hybrid retrieval (`02_refund_policy::chunk_0`)
   - Untrusted context delimiter wrapping (`<<<UNTRUSTED_DATA>>>`)
   - Product-specific answer grounded on Zentara Pro (`30 days`) rather than Zentara Lite.
3. Run a **Tool / Math** query (e.g., `"Calculate 15% of 2400"`), showing deterministic tool execution.
4. Run an **Unanswerable / High-Risk** query to show verification and explicit `ABSTAIN` behaviour when evidence is missing.

### Step B — Compare (`/compare`)
1. Select one of the 3 presets and click **Run Comparison**.
2. Compare `adaptive_cold` against `fixed_max` (B4) and `fixed_small` on cost units, cache-neutral latency, and trace steps.

### Step C — Evaluation (`/evaluation`)
1. Show the prominent **MOCK SOFTWARE VERIFICATION ONLY** banner.
2. Walk through the comparison table and the 8 generated PNG charts from `results/charts/`.
3. Emphasise that the held-out `test` split is **PENDING** until live API keys are configured and the freeze manifest is generated.

### Step D — Components (`/components`)
1. Show the registered components, KB index metadata (`n_docs=12`, `tau_kb=0.3157`), and recent run history.

## 3. Replay Fallback (Forced Escalation)

If live providers are unavailable or you want to demonstrate an escalation trace deterministically without waiting on network calls:
1. Click **Replay Forced-Escalation** in the Playground UI (backed by `results/forced_escalation_replay.json`).
2. Walk through the replayed trace showing initial low-tier generation, verifier failure detection, escalation to a higher tier, and final verified output.

# NeuroRoute Demo Video Checklist

- [ ] Confirm `make demo` succeeds and both backend (`:8000`) and frontend (`:5173`) are running.
- [ ] Show top status pill (`MOCK` or `LIVE`) and state clearly whether the run is MOCK or LIVE.
- [ ] **Playground:** Run Simple Fact (`S`), Tool Math, Private KB (`Zentara Pro` 14-day), and missing-evidence (`Zentara Enterprise`).
- [ ] **Replay Fallback:** Trigger **Replay Forced-Escalation** (`results/forced_escalation_replay.json`) to show escalation DAG.
- [ ] **Compare:** Run canonical preset vs `fixed_large` showing Cost delta, CN Latency delta, no MiniMap overlap, and no `SIMULATED VERIFICATION` badge on unverified fixed baselines.
- [ ] **Evaluation:** Show MOCK banner, comparison table, and 8 PNG charts (including `N/A` abstention-precision labels).
- [ ] **Honesty Close:** State explicitly that LIVE held-out `test` is `PENDING` (unless executed live) and that the keyword classifier is not a safety system.

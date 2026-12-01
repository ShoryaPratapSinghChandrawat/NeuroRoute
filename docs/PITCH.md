# NeuroRoute — Pitch Deck & Judge Q&A

## One-Sentence Pitch
**NeuroRoute is a cost-aware, verification-gated LLM routing engine that dynamically matches each query to the cheapest capable model, tool, or knowledge-base path—escalating or abstaining transparently when evidence is insufficient.**

---

## Slide Outline (9 Slides)

1. **Title & One-Sentence Pitch:** NeuroRoute — Adaptive LLM Routing with Verifiable Grounding and Cost Control.
2. **The Problem:** Fixed large-model pipelines waste 60–90% of spend on simple queries, while naive small-model routing silently hallucinates on high-risk or private-KB queries.
3. **Architecture:** Complexity estimator (`< 0.1 ms`) -> DAG Planner -> Hybrid KB / Tools / Vision -> Tiered Generator (`S/M/L`) -> Independent-Family Verifier -> Escalate or Abstain.
4. **Honesty & Guardrails:** `<<<UNTRUSTED_DATA>>>` prompt-injection boundaries, subject-matched grounding, `PaidSpendGuard` with atomic ledger, and explicit `ABSTAIN` when verification is unavailable.
5. **Live Demo (Playground & Compare):** Simple fact (`S`), tool math, private KB (`Zentara Pro` 14-day vs missing `Zentara Enterprise`), and Replay Forced-Escalation fallback.
6. **Evaluation Rigour:** Paired group-level bootstrap, cache-neutral vs wall-clock latency, selective risk/coverage, ECE/Brier excluding abstentions, and freeze/lock protocol (`freeze_manifest.json` -> `test_run_lock.json`).
7. **Current Status (Transparent Disclosure):** Full pipeline, 87+ backend tests, 7 frontend unit tests, and MOCK validation (`n=32`) verified; LIVE final test on held-out `test` split is **`PENDING`** live API keys.
8. **Scope & Trade-offs:** Vision implemented; ASR cut (requirement (c) partially met); learned router and self-consistency deferred.
9. **Next Steps:** Run live `val` tuning with `GROQ_API_KEY` + `GEMINI_API_KEY`, freeze manifest, execute one-shot held-out `test` split, and run local Chromium acceptance.

---

## 15 Judge Questions & Honest Answers

1. **Are your current accuracy/cost numbers from real LLMs?** No—they are **MOCK SOFTWARE VERIFICATION ONLY** (`split=val`, `n=32`). Live evaluation is `PENDING` API keys.
2. **Is the risk classifier a safety system?** No. It is a deterministic keyword heuristic; we make no claim of high-risk safety.
3. **Why did you cut ASR?** To focus engineering depth on text, vision, hybrid retrieval, verification, and cost governance within the time budget; requirement (c) is honestly marked partially met.
4. **How do you prevent prompt injection from retrieved documents?** All retrieved chunks are wrapped in `<<<UNTRUSTED_DATA>>>` / `<<<END_UNTRUSTED_DATA>>>` delimiters and system prompts instruct models to treat them as data only.
5. **What happens if the verifier fails or is unavailable on a high-risk query?** The engine abstains (`ABSTAIN`) rather than returning an unverified answer.
6. **How do you prevent cache hits from faking low latency?** We report cache-neutral latency (`accumulated_attempt_latency_ms` summing `original_inference_latency_ms`) separately from wall-clock latency.
7. **Can adaptive routing ever be slower or costlier than a baseline?** Yes—on complex/high-risk queries requiring retrieval, verification, and escalation vs `fixed_small`. We document this explicitly in `docs/COMPARE_RESULTS.md`.
8. **How do you stop runaway API spend in LIVE mode?** `PaidSpendGuard` blocks unknown-billing models, enforces a hard live call cap (`--max-live-calls`), and uses an atomic file-locked spend ledger.
9. **Why separate generator and verifier model families?** To reduce correlated blind spots where a model rubber-stamps its own hallucinations.
10. **What prevents test-set leakage?** The held-out `test` split is untouched during development/tuning and guarded by `results/freeze_manifest.json`, `preflight --live`, and one-shot `results/test_run_lock.json`.
11. **What is the routing overhead?** Measured at `0.075 ms` p95 (estimator + planner, excluding model calls)—well under the 50 ms target.
12. **How does it handle concurrent load?** 30 concurrent MOCK requests completed with 0 errors and `117.62 ms` p95 latency.
13. **What happens if a user asks about a product not in the KB (e.g., Zentara Enterprise)?** The grounding guard refuses to substitute another plan's policy and reports insufficient evidence.
14. **Did Playwright E2E run in CI/sandbox?** No—Chromium download is blocked in the sandbox, so browser execution is honestly recorded as `NOT RUN` (6 tests discovered; local Windows PowerShell steps in `docs/LOCAL_BROWSER_ACCEPTANCE.md`).
15. **Why defer the learned router?** Cold-start heuristic + live threshold tuning is auditable, fast, and requires zero training data; learned routing is a clean future extension.

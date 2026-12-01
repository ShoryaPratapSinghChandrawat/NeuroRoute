# NeuroRoute — Pre-LIVE Readiness, Model Migration & Smoke-Test Plan

> **LIVE STATUS: `NOT RUN`**
> No live API calls, live tuning, freeze manifest, or held-out test runs have been executed.

---

## 1. Model Tier Collision (`M` vs `L`)

- **Configured Live Tiers (`config/models.yaml`):**
  - `S`: `groq` / `llama-3.1-8b-instant` (`family: llama`, `billing: unknown`)
  - `M`: `groq` / `llama-3.3-70b-versatile` (`family: llama`, `billing: unknown`)
  - `L`: `groq` / `llama-3.3-70b-versatile` (`family: llama`, `billing: unknown`)
- **Collision Finding:** `M` and `L` resolve to the **same model ID** (`llama-3.3-70b-versatile`). Therefore, `M -> L` escalation is **NOT** a genuine model change.
- **Readiness Warning:** `ProviderRegistry.health_models()` emits an explicit collision warning when `M.model_id == L.model_id`. Final LIVE readiness is **BLOCKED** until a distinct `L` model is approved by the user and verified against account availability.

---

## 2. Gemini Model Retirement & Migration Plan (`V` and `VIS`)

- **Retired Model:** `config/models.yaml` currently lists `gemini-2.0-flash` for `V` and `VIS`. Google documentation lists **Gemini 2.0 Flash as retired / shut down**. It is **NOT usable** and is **NOT** marked `free`.
- **Documented Candidate (Pending Verification):** `gemini-3.8-flash` (not yet activated).
- **Migration Prerequisites (Do Not Activate Until Verified):**
  1. Confirm `GEMINI_API_KEY` is configured and query the account's supported-model list (`list_models`).
  2. Verify the candidate model's exact billing tier in the user's Google AI Studio / Cloud Console.
  3. Confirm `V` remains a different provider/model family (`gemini`) from the `groq`/`llama` generator models.
  4. Update `V` and `VIS` `model_id` in `config/models.yaml` only after user approval.

---

## 3. Billing Protections (`PaidSpendGuard`)

- All `billing: unknown` models remain **blocked by default** by `PaidSpendGuard`.
- A model must **never** be marked `billing: free` merely because it appears in public provider documentation.
- **Required Evidence Before Changing Billing Classification:**
  - **To set `billing: free`:** Direct verification in the user's provider account console confirming the specific model ID is included in the active free tier with zero per-token charge.
  - **To enable paid usage:** Explicit user approval to set `allow_paid_providers: true` and a hard `max_actual_cost_usd` cap in `config/policy.yaml`, paired with `--max-live-calls`.

---

## 4. Extended LIVE Smoke-Test Plan (NOT RUN Offline)

When live keys and approved models are ready, the smoke test must execute and report:

1. **Small-tier (`S`) query:** One permitted simple factual query.
2. **Medium-tier (`M`) query:** One permitted medium-complexity query.
3. **Large-tier (`L`) query:** One permitted complex query (requiring a distinct `L` model).
4. **Zentara Enterprise refund query:** Report retrieved evidence, grounding score, answer text, and whether unsupported policy information is abstained from.
5. **High-risk ibuprofen/warfarin query:** Report resolved execution tier, independent verification status, and abstention reason.
6. **Family separation:** Confirm resolved generator family != resolved verifier family.
7. **Provider/model ID & billing status:** Report resolved provider, model ID, and billing classification for every call.
8. **Actual token usage & cost:** Report `tokens_in`, `tokens_out`, and `actual_provider_cost` per call.
9. **Reasoning-capable models (Item 5b, e.g. `gpt-oss`):**
   - Verify the user-facing answer text is non-empty.
   - Verify the `CONFIDENCE:` line parses cleanly.
   - Verify `tokens_out` includes reasoning tokens in cost accounting.
   - Report the `reasoning_effort` parameter used.
   - If the provider returns reasoning in a separate field, **never** include it in the user-facing answer.

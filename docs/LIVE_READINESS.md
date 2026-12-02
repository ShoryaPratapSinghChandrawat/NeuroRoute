# NeuroRoute — Solo Operator LIVE Readiness Guide

> **LIVE STATUS: `NOT RUN` (Offline Hardened Release)**
> Paid provider dispatch is permanently disabled in this release (`paid_dispatch_not_supported`). Only operator-attested genuinely FREE tiers and local `mock` tiers can be executed.

---

## 1. Trust Boundaries & What Each Status Means

Before running any LIVE command, read these exact distinctions:

1. **Operator-attested billing is NOT a provider signature.**
   - `neuroroute attest billing --free ...` signs a local operator attestation (`operator_attested_free`) using `NEUROROUTE_ATTEST_KEY` under key ID `local-operator-v1`.
   - The HMAC-SHA256 signature proves that a local process holding `NEUROROUTE_ATTEST_KEY` issued the record and that the SQLite record has not been tampered with.
   - It does **not** prove that the upstream provider independently certified the model as free. `provider_billing_independently_verified` remains `false` for operator-attested models.
   - **Symmetric HMAC limitation:** Any local process that possesses `NEUROROUTE_ATTEST_KEY` can both issue and verify local billing/capability attestations. Never store `NEUROROUTE_ATTEST_KEY` in source files, YAML, JSON, SQLite, logs, or transcripts.
   - `NEUROROUTE_ATTEST_KEY` is domain-separated for local billing (`neuroroute:billing:v1:`) and capability (`neuroroute:capability:v1:`) attestations only; it **never** becomes a paid pricing trust root.

2. **Model-list accessibility is NOT generation capability.**
   - `health --models` only verifies whether configured model IDs appear in the provider account's returned model list (`AVAILABLE` vs `NOT IN ACCOUNT LIST`).
   - Account-list access alone leaves `generation_capability_verified=false`, `generation_capability_status="unverified"`, and `independent_verifier_available=false`.

3. **Smoke generation establishes only time-limited, exact-model capability.**
   - Non-dry-run `smoke` executes bounded generation probes against each active tier individually (explicitly probing `L`, `V`, and other active tiers within `--max-live-calls`).
   - Only a non-empty response from the **exact** configured `(provider, model_id)` (with no mock fallback and no fallback-model substitution) creates a signed, TTL-limited `SignedCapabilityAttestation` storing SHA-256 request/response digests (never raw prompts or responses).

4. **Paid generation remains disabled.**
   - All `paid` tiers remain unconditionally blocked with `paid_dispatch_not_supported` regardless of `allow_paid_providers`, environment overrides, pricing trust roots, or token-counting support.

5. **LIVE health does NOT imply held-out evaluation success.**
   - `independent_verifier_available=true` means the configured L/V verifier pair passed local operator billing attestation, exact-model smoke capability probing, account availability checks, and underlying family-independence checks at the time of probing. It does **not** imply evaluation readiness or benchmark performance.

---

## 2. Known Configuration Caveats (`config/models.yaml`)

- All live tiers in `config/models.yaml` start as `billing: unknown` (blocked by default).
- **Tier collision warning:** Configured tiers `M` and `L` currently point to the same model ID (`llama-3.3-70b-versatile`). `health --models` and preflight report a model-tier collision warning until a distinct `L` model is approved and configured.
- **Retired Gemini model note:** Configured `V` and `VIS` list `gemini-2.0-flash`, which Google documentation marks retired/shut down. Live runs require verified accessible replacement model IDs if `gemini-2.0-flash` returns `NOT IN ACCOUNT LIST`.

---

## 3. Solo Operator Windows PowerShell Procedure

Keep **one active PowerShell session** for all steps so `NEUROROUTE_ATTEST_KEY` stays in the process environment without ever being printed or saved to disk.

### Step 1 & 2: Generate and Set `NEUROROUTE_ATTEST_KEY` (Without Displaying It)

```powershell
Set-Location C:\Games\projects\Neuroroute\NeuroRoute-canonical
$env:PYTHONPATH = "$PWD\backend"
$env:NEUROROUTE_PROVIDER_MODE = "auto"

# Generate 32 cryptographically random bytes in memory and assign directly to the process env
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 32
$rng.GetBytes($bytes)
$env:NEUROROUTE_ATTEST_KEY = [Convert]::ToBase64String($bytes)
$rng.Dispose()
[Array]::Clear($bytes, 0, $bytes.Length)
Remove-Variable bytes, rng
```

Requirements for `NEUROROUTE_ATTEST_KEY`:
- At least 32 bytes of cryptographically random key material (raw UTF-8 >= 32 bytes, padded Base64 decoding to >= 32 bytes, or >= 64 hex characters).
- Never echo `$env:NEUROROUTE_ATTEST_KEY`, save it into `.env`, commit it, or include it in logs.

### Step 3: Keep the Same Environment Active Across CLI and Server

Run all CLI commands (`health`, `attest`, `smoke`, `eval`, `preflight`, `dev`) from this same PowerShell session. If you start a new shell later with a different or missing `NEUROROUTE_ATTEST_KEY`, persisted local attestations automatically become **unverified**.

### Step 4 & 5: Inspect Provider Credentials and Model Availability

```powershell
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli health --models
```

Check:
- API key presence per provider (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`).
- `Account` column (`AVAILABLE` vs `NOT IN ACCOUNT LIST`).
- Warnings (`M` vs `L` tier collision, missing attestations, `billing=unknown`).

### Step 6: Manually Verify Free Billing Against Official Provider Consoles

Before attesting any tier, open your official provider billing/pricing page or account console (Groq Console, Google AI Studio / Cloud Console, OpenRouter Models / Activity page) and confirm:
1. The **exact** `provider` and `model_id` is included in your active FREE tier with zero per-token charge.
2. The exact `RPM`, `RPD`, and `TPM` quota limits enforced for your account.

Never certify a paid model as `--free`. `attest billing` refuses configured `paid` models and known paid catalog entries automatically.

### Step 7: Record `attest billing` Separately for Each Genuinely FREE Tier

Replace `<RPM>`, `<RPD>`, `<TPM>`, and `<SOURCE>` with the real values verified in Step 6:

```powershell
# Example pattern (run separately for each genuinely FREE tier among S, M, L, V, VIS):
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli attest billing --tier S --free --rpm <RPM> --rpd <RPD> --tpm <TPM> --source "Groq console limits page verified YYYY-MM-DD"
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli attest billing --tier V --free --rpm <RPM> --rpd <RPD> --tpm <TPM> --source "Google AI Studio free tier verified YYYY-MM-DD"
```

Optional `--ttl-s <SECONDS>` sets a shorter expiry horizon (default `3600` seconds, max `86400` seconds).
Supported tiers are `S`, `M`, `L`, `V`, `VIS`. There is **no** `--paid` flag.

### Step 8: Preview Smoke Plan, Then Run Non-Dry-Run `smoke` When Ready

Preview offline first (zero network calls, creates no attestations):

```powershell
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli smoke --dry-run --max-live-calls 12
```

When ready to send real bounded generation requests against your attested free tiers:

```powershell
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli smoke --max-live-calls 12
```

`smoke` performs account model-list checks first, probes each active tier individually (prioritizing `L` and `V`), signs capability attestations only on non-empty exact-model matches, runs the smoke queries within `--max-live-calls`, and recomputes `health` afterward.

### Step 9: Run Non-Held-Out Evaluation Dry-Run and Preflight

Inspect call estimates and remaining LIVE readiness blockers without running held-out test evaluation:

```powershell
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli eval --split val --live --dry-run
C:\Games\projects\Neuroroute\.venv\Scripts\python.exe -m neuroroute.cli preflight --live
```

Notice `--split test --final` remains protected and should never be invoked until all LIVE readiness blockers, freeze manifests, and user sign-offs are complete.

### Step 10: Interpreting Status and Failure Messages

| Signal / Error | Meaning & Action |
| :--- | :--- |
| `NEUROROUTE_ATTEST_KEY is not set ...` | Key missing in current environment. Generate/set a >= 32-byte key in the active PowerShell process. |
| `NEUROROUTE_ATTEST_KEY is invalid: requires at least 32 bytes...` | Key is too short, trivial, or malformed. Replace with 32 random bytes. Raw value is never shown. |
| `operator_attested_free` / `operator_attestation_valid=true` | Local HMAC billing attestation verified against current `NEUROROUTE_ATTEST_KEY` and unexpired. |
| `generation_capability_verified=false` / `gen_cap=unverified` | No valid non-expired `SignedCapabilityAttestation` exists for the model (or key mismatch). |
| `FAILED_MODEL_AVAILABILITY` | One or more configured models returned `NOT IN ACCOUNT LIST`; smoke aborted before generation. |
| `FAILED_ATTESTATION_KEY` | Non-dry-run `smoke` could not load valid `NEUROROUTE_ATTEST_KEY` to sign capability records. |
| `paid_dispatch_not_supported` | Paid generation was attempted and blocked. Paid execution is disabled in this release. |
| `generator/verifier underlying families overlap` | Resolved `L` and `V` (including fallbacks) share the same model family; `independent_verifier_available` stays `false`. |
| `billing_attestation ... expired` / `Verification ... expired` | Re-verify free status in the provider console and re-run `attest billing` / `smoke`. |

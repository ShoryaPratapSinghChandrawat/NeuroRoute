# Zentara Labs — Customer Onboarding Guide

New Zentara Labs organizations complete onboarding in five standard steps:

1. **Workspace Creation:** Register at `console.zentaralabs.example` and verify the organization domain via a DNS TXT record (`zentara-verify=...`).
2. **API Key Generation:** Create a scoped API key in Settings -> API Keys. Keys use the prefix **`znt_live_`** for production and **`znt_test_`** for sandbox environments.
3. **Budget Guardrails:** Configure a hard monthly spend ceiling (default sandbox ceiling is **$0**).
4. **SDK Integration:** Install the official Python client (`zentara-sdk>=2.4.0`) or call the REST endpoint at `https://api.zentaralabs.example/v2/infer`.
5. **Production Readiness Review (Edge only):** Complete a **45-minute architecture review** with your assigned Technical Account Manager before VPC cutover.

# Zentara Labs — Security & Data Retention Policy

Zentara Labs enforces strict encryption and retention controls across all tiers.

- **Encryption in transit:** **TLS 1.3** mandatory for all API and console endpoints.
- **Encryption at rest:** **AES-256-GCM** with customer-managed KMS keys available on Zentara Edge.
- **Prompt & completion retention:**
  - Zentara Lite: **30 days** for abuse monitoring.
  - Zentara Pro: **7 days** default, configurable down to **24 hours**.
  - Zentara Edge: **Zero data retention (0 days)** by default; no prompts are stored on disk.
- **Training policy:** Zentara Labs **never uses customer prompts or completions to train foundation models** on any paid tier.
- **Compliance certifications:** **SOC 2 Type II** (renewed March 2026) and **ISO/IEC 27001:2022**.
- **Vulnerability disclosure:** Report security issues to **security@zentaralabs.example**; critical P0 patches are deployed within **24 hours**.

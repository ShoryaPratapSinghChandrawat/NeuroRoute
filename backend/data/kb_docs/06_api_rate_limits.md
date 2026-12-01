# Zentara Labs — API Rate Limits by Plan

Rate limits are enforced per organization using a sliding-window token bucket.

| Plan | Requests per Minute (RPM) | Tokens per Minute (TPM) | Max Concurrent Streams |
|---|---|---|---|
| Zentara Lite | **60 RPM** | **120,000 TPM** | **5** |
| Zentara Pro | **600 RPM** | **1,200,000 TPM** | **25** |
| Zentara Edge | **5,000 RPM** | **10,000,000 TPM** | **200** |

- Exceeding any limit returns HTTP **429 Too Many Requests** with a `Retry-After` header in seconds.
- Burst allowance: **20% short-term burst** for up to 10 seconds on Pro and Edge plans.
- Maximum request payload size is **10 MB** across all tiers.

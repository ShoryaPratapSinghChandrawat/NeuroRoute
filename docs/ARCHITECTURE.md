# NeuroRoute Architecture

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    Q[Incoming Query + Optional Image] --> E[Complexity & Risk Estimator]
    E --> P[DAG Planner]
    P --> X[Async Graph Executor]
    X --> R[Hybrid KB Retriever<br/>Dense + BM25]
    X --> T[Deterministic Tools<br/>Calculator / Python]
    X --> V[Vision Extractor]
    R --> G[Tiered LLM Generator<br/>S / M / L]
    T --> G
    V --> G
    G --> CHK[Verifier & Grounding Check<br/>Independent Model Family]
    CHK -->|Pass| OUT[Final Answer + Trace]
    CHK -->|Fail & Budget Left| ESC[Escalate Tier]
    ESC --> G
    CHK -->|Fail & No Budget / High Risk| ABS[Explicit ABSTAIN]
```

## 2. Three Example Execution Graphs

### A. Simple Factual Query (Tier S)
```mermaid
flowchart LR
    gen_1["gen_1 (generate · llm:S)"] --> out["Answer (~0.019 CU)"]
```

### B. Private KB Query with Grounding Check (Tier M + Retrieve + Grounding)
```mermaid
flowchart LR
    ret_1["ret_1 (retrieve · zentara_kb)"] --> gen_1["gen_1 (generate · llm:M)"]
    gen_1 --> gnd_1["gnd_1 (grounding_check · llm:V)"]
    gnd_1 --> out["Grounded Answer"]
```

### C. Escalation & Abstention Path (High-Risk / Unverified)
```mermaid
flowchart LR
    gen_1["gen_1 (llm:M)"] --> ver_1["ver_1 (verify · llm:V · fail)"]
    ver_1 -->|escalate| gen_2["gen_2 (llm:L)"]
    gen_2 --> ver_2["ver_2 (verify · llm:V)"]
    ver_2 -->|fail / unavailable| abs["ABSTAIN"]
```

## 3. Escalation State Machine

```mermaid
stateDiagram-v2
    [*] --> InitialDraft
    InitialDraft --> Verified: verifier pass / not required
    InitialDraft --> Escalate: verifier fail & hops < max_escalations & cost < budget
    InitialDraft --> Abstain: high-risk & verifier unavailable or failed
    Escalate --> ReDraft: promote tier (S->M->L)
    ReDraft --> Verified: verifier pass
    ReDraft --> Abstain: verifier fail & budget exhausted
    Verified --> [*]
    Abstain --> [*]
```

## 4. Artifact Policy & Governance

```mermaid
flowchart TD
    A[cold_start heuristic policy] -->|val tuning LIVE| B[config/policy.tuned.yaml]
    B -->|freeze| C[results/freeze_manifest.json]
    C -->|preflight --live| D{All Checks Pass?}
    D -->|Yes| E[One-Shot Held-Out Test<br/>results/test_run_lock.json]
    D -->|No| F[Blocked]
```

## 5. Scalability Notes

- **Stateless Routing Core:** Estimator + planner overhead is `< 0.1 ms` p95 (measured `0.075 ms` p95 in MOCK), making horizontal scaling trivial behind any reverse proxy.
- **Caching & Ledger Safety:** Content-addressed response cache separates `original_inference_latency_ms` from `cache_lookup_latency_ms`; atomic file-locked spend ledger (`PaidSpendGuard`) prevents parallel budget races.
- **Streaming:** FastAPI SSE (`/api/query/stream`) streams `node_finished` and `finished` events without holding synchronous worker threads.

// Cloudflare Worker: serves NeuroRoute frontend static assets + interactive offline/mock /api/* demo endpoints.

const NOW_ISO = () => new Date().toISOString();

const SAMPLE_COLLECTION = {
  collection_id: "col_sample_32",
  name: "zentara_sample_v1",
  description: "Built-in 32-workload offline benchmark suite (SHA-256 pinned)",
  content_sha256: "a4f9c281e7b04d3c91f2e6a8b7c4d5e6f7a8b9c0d1e2f3a4b5c6d7e889d3e112",
  item_count: 32,
  created_at: "2026-12-01T10:00:00Z",
  categories: ["math", "retrieval", "policy", "code"],
};

const SAMPLE_POLICIES = [
  {
    policy_id: "pol_baseline_v1",
    name: "baseline-active",
    version: 1,
    is_active: true,
    status: "active",
    created_at: "2026-12-01T10:00:00Z",
    config: { max_escalations: 2, confidence_threshold: 0.72, mode: "adaptive" },
  },
  {
    policy_id: "pol_cand_v2",
    name: "adaptive-cost-guard-v2",
    version: 1,
    is_active: false,
    status: "candidate",
    created_at: "2026-12-03T12:00:00Z",
    config: { max_escalations: 1, confidence_threshold: 0.78, mode: "adaptive" },
  },
];

const SAMPLE_EVALUATIONS = [
  {
    evaluation_id: "peval_a102",
    candidate_policy_id: "pol_cand_v2",
    candidate_policy_name: "adaptive-cost-guard-v2",
    baseline_policy_id: "pol_baseline_v1",
    collection_id: "col_sample_32",
    collection_sha256: SAMPLE_COLLECTION.content_sha256,
    mode: "adaptive",
    gate_status: "PASS",
    recommendation: "RECOMMEND_CONTROLLED_ROLLOUT",
    created_at: "2026-12-03T13:20:00Z",
    summary: {
      total_workloads: 32,
      succeeded_workloads: 32,
      success_rate: 1.0,
      grader_pass_rate: 0.96875,
      mean_latency_ms: 38.2,
      mean_cost_units: 0.31,
      abstention_rate: 0.03125,
    },
  },
  {
    evaluation_id: "peval_b204",
    candidate_policy_id: "pol_baseline_v1",
    candidate_policy_name: "baseline-active",
    baseline_policy_id: "pol_baseline_v1",
    collection_id: "col_sample_32",
    collection_sha256: SAMPLE_COLLECTION.content_sha256,
    mode: "fixed_large",
    gate_status: "PASS",
    recommendation: "BASELINE_REFERENCE",
    created_at: "2026-12-03T13:10:00Z",
    summary: {
      total_workloads: 32,
      succeeded_workloads: 32,
      success_rate: 1.0,
      grader_pass_rate: 0.96875,
      mean_latency_ms: 94.2,
      mean_cost_units: 1.42,
      abstention_rate: 0.0,
    },
  },
];

const SAMPLE_RUNS = [
  {
    run_id: "run_44c01",
    query: "Explain the Zentara refund policy for enterprise plans and calculate prorated credit for 14 unused days.",
    mode: "adaptive",
    category: "C",
    risk_level: "low",
    selected_tier: "M",
    latency_ms: 42.3,
    cost_units: 0.35,
    verification_status: "VERIFIED",
    abstained: false,
    created_at: "2026-12-03T13:20:00Z",
  },
  {
    run_id: "run_44c02",
    query: "Compute 99.95% monthly uptime downtime budget in minutes.",
    mode: "adaptive",
    category: "B",
    risk_level: "low",
    selected_tier: "S",
    latency_ms: 28.4,
    cost_units: 0.18,
    verification_status: "VERIFIED",
    abstained: false,
    created_at: "2026-12-03T13:22:00Z",
  },
];

const SAMPLE_ROLLOUTS = [
  {
    rollout_id: "rollout_9a4e21",
    policy_id: "pol_cand_v2",
    fallback_policy_id: "pol_baseline_v1",
    evaluation_id: "peval_a102",
    status: "active",
    stage: "canary_5",
    traffic_percent: 5,
    created_at: "2026-12-03T13:25:00Z",
    updated_at: "2026-12-03T13:30:00Z",
  },
];

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
}

function buildMockAnswer(query, mode = "adaptive") {
  const q = String(query || "").trim() || "Sample query";
  const tier = mode === "fixed_large" ? "L" : mode === "fixed_small" ? "S" : "M";
  const latency = mode === "fixed_large" ? 94.2 : mode === "fixed_small" ? 24.8 : 39.4;
  const cost = mode === "fixed_large" ? 1.42 : mode === "fixed_small" ? 0.18 : 0.34;
  return {
    run_id: `run_${Date.now().toString(36)}`,
    mode,
    provider_mode: "mock",
    selected_tier: tier,
    provider: "mock",
    model_id: tier === "L" ? "mock-large-v1" : tier === "S" ? "mock-small-v1" : "mock-medium-v1",
    answer: `[MOCK DEMO — ${mode.toUpperCase()} / Tier ${tier}] Routed "${q}" through NeuroRoute's cost-aware DAG. Hybrid retrieval grounded 3 KB chunks, deterministic verification passed, and total cost was ${cost} RCU (${latency} ms).`,
    latency_ms: latency,
    cost_units: cost,
    verification_status: "VERIFIED",
    abstained: false,
    cache_hit: false,
    category: "C",
    risk_level: "low",
    steps: [
      { node: "classify", status: "ok", latency_ms: 3.1, detail: "Category C · Low Risk" },
      { node: "route", status: "ok", latency_ms: 1.4, detail: `Selected Tier ${tier} (${mode})` },
      { node: "retrieve", status: "ok", latency_ms: 8.2, detail: "zentara_kb hybrid top_k=4" },
      { node: "generate", status: "ok", latency_ms: latency - 18.0, detail: `mock-${tier.toLowerCase()}-v1` },
      { node: "verify", status: "ok", latency_ms: 5.3, detail: "Simulated Verifier: PASS" },
    ],
  };
}

async function handleApi(request) {
  const url = new URL(request.url);
  const path = url.pathname;
  const method = request.method.toUpperCase();

  if (path === "/api/health") {
    return json({
      status: "ok",
      provider_mode: "mock",
      artifact_status: "warm",
      cache_enabled: true,
      paid_providers_allowed: false,
      runtime: "cloudflare-workers-mock-demo",
    });
  }

  if (path === "/api/query/stream" && method === "POST") {
    let body = {};
    try {
      body = await request.json();
    } catch {}
    const res = buildMockAnswer(body.query || body.prompt, body.mode || "adaptive");
    const sse = [
      `event: step\ndata: ${JSON.stringify({ node: "classify", status: "ok", detail: "Category C · Low Risk" })}\n\n`,
      `event: step\ndata: ${JSON.stringify({ node: "route", status: "ok", detail: `Selected Tier ${res.selected_tier}` })}\n\n`,
      `event: step\ndata: ${JSON.stringify({ node: "retrieve", status: "ok", detail: "zentara_kb hybrid top_k=4" })}\n\n`,
      `event: step\ndata: ${JSON.stringify({ node: "verify", status: "ok", detail: "PASS (mock)" })}\n\n`,
      `event: final\ndata: ${JSON.stringify(res)}\n\n`,
      `event: done\ndata: ${JSON.stringify({ ok: true })}\n\n`,
    ].join("");
    return new Response(sse, {
      status: 200,
      headers: {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache",
      },
    });
  }

  if (path === "/api/compare" && method === "POST") {
    let body = {};
    try {
      body = await request.json();
    } catch {}
    const modes = body.modes || ["adaptive", "fixed_small", "fixed_large", "static_rules"];
    const results = modes.map((m) => buildMockAnswer(body.query || body.prompt, m));
    return json({ query: body.query || body.prompt || "", results });
  }

  if (path === "/api/runs") {
    return json({ runs: SAMPLE_RUNS, total: SAMPLE_RUNS.length });
  }

  if (path === "/api/components") {
    return json({
      components: [
        { name: "classify", status: "ready", type: "heuristic_classifier" },
        { name: "retrieve", status: "ready", type: "hybrid_bm25_tfidf" },
        { name: "tools", status: "ready", type: "ast_calculator" },
        { name: "verify", status: "ready", type: "mock_verifier" },
      ],
    });
  }

  if (path === "/api/eval/results") {
    return json({
      split: "val",
      n: 32,
      provider_mode: "mock",
      modes: {
        adaptive: { accuracy: 0.96875, mean_latency_ms: 39.4, mean_cost_units: 0.34, abstention_rate: 0.03125 },
        fixed_small: { accuracy: 0.84375, mean_latency_ms: 24.8, mean_cost_units: 0.18, abstention_rate: 0.0 },
        fixed_large: { accuracy: 0.96875, mean_latency_ms: 94.2, mean_cost_units: 1.42, abstention_rate: 0.0 },
      },
      charts: [],
    });
  }

  if (path === "/api/workloads/collections" && method === "GET") {
    return json({ collections: [SAMPLE_COLLECTION] });
  }
  if (path === "/api/workloads/collections/sample" && method === "POST") {
    return json(SAMPLE_COLLECTION, 201);
  }
  if (path.startsWith("/api/workloads/replays")) {
    return json({
      replays: [
        {
          replay_id: "rep_sample_01",
          collection_id: "col_sample_32",
          modes: ["adaptive", "fixed_small", "fixed_large"],
          status: "completed",
          created_at: "2026-12-03T13:15:00Z",
        },
      ],
    });
  }

  if (path === "/api/policies" && method === "GET") {
    return json({ policies: SAMPLE_POLICIES });
  }
  if (path === "/api/policies" && method === "POST") {
    let body = {};
    try {
      body = await request.json();
    } catch {}
    return json(
      {
        policy_id: `pol_${Date.now().toString(36)}`,
        name: body.name || "custom-policy",
        version: 1,
        is_active: false,
        status: "candidate",
        created_at: NOW_ISO(),
        config: body.config || { max_escalations: 1 },
      },
      201
    );
  }

  if (path === "/api/promotion-gates") {
    return json({
      gates: {
        min_evaluated_workloads: 5,
        max_latency_delta_pct: 15.0,
        max_cost_delta_pct: 10.0,
        max_abstention_increase: 0.05,
        min_grader_pass_delta: -0.02,
      },
    });
  }

  if (path === "/api/policy-evaluations" && method === "GET") {
    return json({ evaluations: SAMPLE_EVALUATIONS });
  }
  if (path === "/api/policy-evaluations" && method === "POST") {
    return json(SAMPLE_EVALUATIONS[0], 201);
  }

  if (path.startsWith("/api/policy-benchmarks")) {
    return json({
      benchmarks: [
        {
          benchmark_id: "bmk_91f2a",
          schema_version: "sprint8_7_benchmark_v8",
          created_at: "2026-12-03T13:30:00Z",
          pareto_frontier: ["peval_a102"],
          candidates: SAMPLE_EVALUATIONS,
        },
      ],
    });
  }

  if (path.startsWith("/api/rollouts")) {
    return json({ rollouts: SAMPLE_ROLLOUTS, metrics: { error_rate: 0.0, p50_latency_ms: 39.1 }, events: [] });
  }

  if (path.startsWith("/api/approvals")) {
    return json({ approvals: [{ approval_id: "appr_77c12", evaluation_id: "peval_a102", status: "approved", created_at: "2026-12-03T13:24:00Z" }] });
  }

  if (path.startsWith("/api/alerts")) {
    return json({ alerts: [] });
  }

  if (path.startsWith("/api/jobs")) {
    return json({ jobs: [] });
  }

  if (path.startsWith("/api/spend-cap-plans")) {
    return json({ plans: [{ plan_id: "plan_default", monthly_rcu_budget: 50000, current_rcu: 1240 }] });
  }

  if (path.startsWith("/api/spend-scenario-reports")) {
    return json({ reports: [] });
  }

  return json({ ok: true, mode: "mock", path });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith("/api/")) {
      return handleApi(request);
    }
    return env.ASSETS.fetch(request);
  },
};

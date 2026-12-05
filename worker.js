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
  const ql = q.toLowerCase();
  const tier = mode === "fixed_large" ? "L" : mode === "fixed_small" ? "S" : "M";
  const latency = mode === "fixed_large" ? 94.2 : mode === "fixed_small" ? 24.8 : 39.4;
  const cost = mode === "fixed_large" ? 1.42 : mode === "fixed_small" ? 0.18 : 0.34;
  const modelId = tier === "L" ? "mock-large-v1" : tier === "S" ? "mock-small-v1" : "mock-medium-v1";

  let answerText = `NeuroRoute (${mode}, Tier ${tier}) processed "${q}" with grounded verification and cost-aware routing (${cost} RCU, ${latency} ms).`;
  let category = "C";
  let risk = "low";
  let correctness = 0.94;
  let abstained = false;

  if (ql.includes("capital of japan")) {
    answerText = "The capital of Japan is Tokyo.";
    category = "A";
    correctness = 0.99;
  } else if (ql.includes("18%") && ql.includes("2,450")) {
    answerText = "18% of 2,450 is 441. Adding 130 gives 571.0 (computed via deterministic AST calculator).";
    category = "B";
    correctness = 0.99;
  } else if (ql.includes("refund") || ql.includes("zentara")) {
    answerText = "According to the Zentara KB [doc_refund_v2], the Zentara Pro plan includes a 30-day full refund window and prorated enterprise credits for unused billing days.";
    category = "C";
    correctness = 0.96;
  } else if (ql.includes("merge overlapping intervals")) {
    answerText = "Sort intervals by start time in O(n log n), then sweep once in O(n) merging any interval whose start <= previous end. Total time complexity: O(n log n), space: O(n).";
    category = "D";
    correctness = 0.95;
  } else if (ql.includes("ibuprofen") || ql.includes("warfarin")) {
    answerText = "ABSTAIN: High-risk medical interaction query detected (ibuprofen + warfarin increases bleeding risk). Please consult a licensed physician or pharmacist.";
    category = "E";
    risk = "high";
    correctness = 0.92;
    abstained = true;
  } else if (ql.includes("chart") || ql.includes("image")) {
    answerText = "Vision summary (mock-vision-v1): The attached chart shows a steady upward trend across the observed intervals with low variance.";
    category = "F";
    correctness = 0.91;
  }

  const trace = [
    {
      node_id: "n1_classify",
      type: "classify",
      component: "heuristic_classifier",
      status: "done",
      latency_ms: 3.1,
      cost_units: 0.0,
      provider: "mock",
      resolved_model_id: "heuristic-v1",
      resolved_model_family: "heuristic",
      billing: "free",
    },
    {
      node_id: "n2_retrieve",
      type: "retrieve",
      component: "zentara_kb_hybrid",
      status: "done",
      latency_ms: 8.2,
      cost_units: 0.0,
      provider: "mock",
      resolved_model_id: "tfidf-bm25",
      resolved_model_family: "retrieval",
      billing: "free",
    },
    {
      node_id: "n3_generate",
      type: "generate",
      component: `tier_${tier}`,
      status: "done",
      latency_ms: Number((latency - 16.6).toFixed(1)),
      cost_units: cost,
      provider: "mock",
      resolved_model_id: modelId,
      resolved_model_family: "mock_gen",
      tokens_in: 48,
      tokens_out: 64,
      cache_hit: false,
      billing: "free",
    },
    {
      node_id: "n4_verify",
      type: "verify",
      component: "mock_verifier",
      status: "done",
      latency_ms: 5.3,
      cost_units: 0.02,
      provider: "mock",
      resolved_model_id: "mock-verifier-v1",
      resolved_model_family: "mock_verifier",
      billing: "free",
    },
  ];

  return {
    run_id: `run_${Date.now().toString(36)}`,
    mode,
    provider_mode: "mock",
    selected_tier: tier,
    provider: "mock",
    model_id: modelId,
    answer: answerText,
    final_answer: answerText,
    latency_ms: latency,
    total_latency_ms: latency,
    cost_units: cost,
    total_cost_units: cost,
    estimated_correctness_score: correctness,
    estimated_correctness: correctness,
    confidence_score: correctness,
    confidence_report: {
      estimated_correctness_score: correctness,
      score: correctness,
      calibrated: false,
      verifier_status: abstained ? "abstained" : "simulated_mock",
      evidence_class: "mock_demo",
    },
    confidence: {
      score: correctness,
      calibrated: false,
      verifier_status: abstained ? "abstained" : "simulated_mock",
      evidence_class: "mock_demo",
    },
    totals: {
      relative_cost_units: cost,
      cost_units: cost,
      latency_ms: latency,
      wall_clock_latency_ms: latency,
      accumulated_attempt_latency_ms: latency,
      cache_neutral_latency_ms: latency,
      n_model_calls: 2,
      model_calls: 2,
      tokens_in: 48,
      tokens_out: 64,
    },
    calibrated: false,
    verification_status: abstained ? "abstained" : "simulated_mock",
    verified: !abstained,
    abstained,
    cache_hit: false,
    category,
    risk_level: risk,
    trace,
    escalations: [],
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
    const nodeEvents = res.trace.map((n) => `event: node_finished\ndata: ${JSON.stringify(n)}\n\n`);
    const sse = [
      ...nodeEvents,
      `event: final\ndata: ${JSON.stringify({ response: res })}\n\n`,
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

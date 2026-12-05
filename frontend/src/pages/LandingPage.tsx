import { useEffect, useState } from "react";

interface Props {
  onLaunchConsole: (tab?: "playground" | "compare" | "workload-lab" | "policy-intelligence" | "reliability-center") => void;
}

interface ModelNode {
  id: string;
  label: string;
  icon: string;
  posClass: string;
  latencyPct: number;
  costPct: number;
  qualityPct: number;
  tier: string;
}

const MODEL_NODES: ModelNode[] = [
  { id: "fast", label: "Fast Model", icon: "⚡", posClass: "nr-node-fast", latencyPct: 92, costPct: 22, qualityPct: 78, tier: "Tier S" },
  { id: "reasoning", label: "Reasoning Model", icon: "◈", posClass: "nr-node-reasoning", latencyPct: 68, costPct: 54, qualityPct: 97, tier: "Tier L" },
  { id: "creative", label: "Creative Model", icon: "✦", posClass: "nr-node-creative", latencyPct: 74, costPct: 48, qualityPct: 91, tier: "Tier M" },
  { id: "code", label: "Code Model", icon: "</>", posClass: "nr-node-code", latencyPct: 80, costPct: 42, qualityPct: 95, tier: "Tier M" },
  { id: "multimodal", label: "Multimodal Model", icon: "▣", posClass: "nr-node-multimodal", latencyPct: 70, costPct: 58, qualityPct: 93, tier: "Tier VIS" },
];

const PIPELINE_STAGES = [
  { id: "req", label: "Request", icon: "💬" },
  { id: "router", label: "Intelligent Router", icon: "☍" },
  { id: "model", label: "Selected Model", icon: "◈" },
  { id: "resp", label: "Response", icon: "✦" },
];

export function LandingPage({ onLaunchConsole }: Props) {
  const [activeModelIdx, setActiveModelIdx] = useState(1);
  const [pipelineStep, setPipelineStep] = useState(1);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setPipelineStep((s) => (s + 1) % PIPELINE_STAGES.length);
    }, 1800);
    return () => window.clearInterval(timer);
  }, []);

  const selectedModel = MODEL_NODES[activeModelIdx];

  return (
    <div className="nr-landing">
      {/* HERO SECTION */}
      <section className="nr-hero">
        {/* LEFT COLUMN */}
        <div className="nr-hero-left">
          <div className="nr-pill-badge">
            <span className="nr-pill-dot" />
            ADAPTIVE MULTI-MODEL INFERENCE
          </div>

          <h1 className="nr-hero-title">
            Every request.
            <br />
            <span className="nr-gradient-text">The right model.</span>
          </h1>

          <p className="nr-hero-sub">
            Route AI inference intelligently across models for the right balance of speed,
            quality, and cost — with hybrid retrieval, deterministic tools, and auditable
            promotion gates.
          </p>

          <div className="nr-cta-row">
            <button
              className="nr-btn-primary"
              onClick={() => onLaunchConsole("playground")}
            >
              Start building <span aria-hidden="true">→</span>
            </button>
            <button
              className="nr-btn-secondary"
              onClick={() => onLaunchConsole("reliability-center")}
            >
              ▷ Explore the platform
            </button>
          </div>

          <div className="nr-hero-highlights">
            <div className="nr-highlight-item">
              <span className="nr-hl-icon">◈</span>
              <span>Multi-Model<br />Routing</span>
            </div>
            <div className="nr-highlight-item">
              <span className="nr-hl-icon">⚡</span>
              <span>Adaptive<br />&amp; Efficient</span>
            </div>
            <div className="nr-highlight-item">
              <span className="nr-hl-icon">&lt;/&gt;</span>
              <span>Developer<br />Ready</span>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN — 3D NEURAL CORE + 5 FLOATING MODEL PANELS */}
        <div className="nr-hero-right">
          <div className="nr-stage-3d">
            {/* Glowing SVG energy conduits connecting 5 models to center */}
            <svg className="nr-conduits" viewBox="0 0 600 380" aria-hidden="true">
              <defs>
                <linearGradient id="nrBeam" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="#933CFF" />
                  <stop offset="50%" stopColor="#347BFF" />
                  <stop offset="100%" stopColor="#35DFFF" />
                </linearGradient>
              </defs>
              <path d="M 140 90 Q 220 130 300 190" className={`nr-beam ${activeModelIdx === 0 ? "active" : ""}`} />
              <path d="M 300 45 L 300 190" className={`nr-beam ${activeModelIdx === 1 ? "active" : ""}`} />
              <path d="M 480 95 Q 390 135 300 190" className={`nr-beam ${activeModelIdx === 2 ? "active" : ""}`} />
              <path d="M 95 205 Q 190 200 300 190" className={`nr-beam ${activeModelIdx === 3 ? "active" : ""}`} />
              <path d="M 505 215 Q 410 205 300 190" className={`nr-beam ${activeModelIdx === 4 ? "active" : ""}`} />
            </svg>

            {/* 5 Floating 3D Glass Model Panels */}
            {MODEL_NODES.map((m, idx) => (
              <button
                key={m.id}
                type="button"
                className={`nr-model-card ${m.posClass} ${activeModelIdx === idx ? "active" : ""}`}
                onMouseEnter={() => setActiveModelIdx(idx)}
                onClick={() => setActiveModelIdx(idx)}
              >
                <span className="nr-model-icon">{m.icon}</span>
                <span className="nr-model-label">{m.label}</span>
              </button>
            ))}

            {/* Central Holographic 3D Glass Sphere */}
            <div className="nr-core-wrapper">
              <div className="nr-orbit nr-orbit-1" />
              <div className="nr-orbit nr-orbit-2" />
              <div className="nr-orbit nr-orbit-3" />
              <div className="nr-core-sphere">
                <span className="nr-core-n">N</span>
              </div>
              <div className="nr-core-pedestal" />
            </div>
          </div>

          {/* LIVE HORIZONTAL ROUTING PIPELINE */}
          <div className="nr-pipeline">
            {PIPELINE_STAGES.map((st, idx) => (
              <div key={st.id} className="nr-pipe-wrap">
                <div className={`nr-pipe-node ${pipelineStep === idx ? "active" : ""}`}>
                  <span className="nr-pipe-icon">{st.icon}</span>
                  <span>{st.label}</span>
                </div>
                {idx < PIPELINE_STAGES.length - 1 && <span className="nr-pipe-arrow">›</span>}
              </div>
            ))}
          </div>

          {/* ROUTING INSIGHT & INFERENCE METRICS */}
          <div className="nr-insight-panel">
            <div className="nr-insight-left">
              <div className="nr-panel-heading">↗ Routing Insight · {selectedModel.label} ({selectedModel.tier})</div>
              <svg viewBox="0 0 280 86" className="nr-insight-svg" aria-hidden="true">
                <path d="M 28 43 C 85 43, 105 18, 175 18" className="nr-branch" />
                <path d="M 28 43 L 175 43" className="nr-branch active" />
                <path d="M 28 43 C 85 43, 105 68, 175 68" className="nr-branch" />
                <circle cx="28" cy="43" r="10" fill="#11102E" stroke="#933CFF" strokeWidth="2" />
                <circle cx="175" cy="18" r="8" fill="#11102E" stroke="#64748b" strokeWidth="1.5" />
                <circle cx="175" cy="43" r="11" fill="#933CFF" stroke="#35DFFF" strokeWidth="2" />
                <circle cx="175" cy="68" r="8" fill="#11102E" stroke="#64748b" strokeWidth="1.5" />
                <circle cx="235" cy="43" r="10" fill="#35DFFF" />
                <path d="M 186 43 L 225 43" stroke="#35DFFF" strokeWidth="2" />
                <text x="231" y="47" fill="#050611" fontSize="12" fontWeight="bold">✓</text>
              </svg>
            </div>

            <div className="nr-insight-right">
              <div className="nr-panel-heading">
                ▥ Inference Metrics <span className="nr-demo-tag">MOCK DEMO</span>
              </div>
              <div className="nr-metric-row">
                <span>⚡ Latency</span>
                <div className="nr-bar-track">
                  <div className="nr-bar-fill cyan" style={{ width: `${selectedModel.latencyPct}%` }} />
                </div>
              </div>
              <div className="nr-metric-row">
                <span>◎ Cost</span>
                <div className="nr-bar-track">
                  <div className="nr-bar-fill violet" style={{ width: `${selectedModel.costPct}%` }} />
                </div>
              </div>
              <div className="nr-metric-row">
                <span>★ Quality</span>
                <div className="nr-bar-track">
                  <div className="nr-bar-fill cyan" style={{ width: `${selectedModel.qualityPct}%` }} />
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION A — HOW NEUROROUTE WORKS */}
      <section id="how-it-works" className="nr-section">
        <h2 className="nr-section-title">How NeuroRoute Works</h2>
        <div className="nr-grid-4">
          {[
            { n: "01", title: "Classify & Budget", desc: "Tags category, complexity, and risk while enforcing strict RCU cost, latency, and escalation caps." },
            { n: "02", title: "Intelligent Routing", desc: "Selects the optimal model tier (S / M / L) and invokes hybrid TF-IDF + BM25 retrieval or AST math tools." },
            { n: "03", title: "Verify or Abstain", desc: "Runs independent verification, escalates on low confidence within budget, or explicitly abstains on high risk." },
            { n: "04", title: "Govern & Rollout", desc: "Validates candidate policies on SHA-256 pinned workloads with 5-metric Pareto benchmarks and safe canary rollbacks." },
          ].map((s) => (
            <div key={s.n} className="card nr-step-card">
              <div className="nr-step-num">{s.n}</div>
              <h3>{s.title}</h3>
              <p className="muted">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* SECTION B — DEVELOPER EXPERIENCE */}
      <section id="developers" className="nr-section">
        <div className="nr-dev-grid">
          <div>
            <div className="nr-pill-badge">DEVELOPER EXPERIENCE</div>
            <h2 className="nr-section-title" style={{ textAlign: "left" }}>
              One streaming API.<br />Full observability.
            </h2>
            <p className="muted">
              Stream step-by-step DAG execution traces, token accounting, cache hits, and
              verification status over standard SSE — with offline mock parity for CI.
            </p>
            <button className="nr-btn-primary" onClick={() => onLaunchConsole("playground")}>
              Try Live Playground →
            </button>
          </div>
          <div className="card nr-code-card">
            <div className="nr-code-header">
              <span className="nr-dot red" />
              <span className="nr-dot amber" />
              <span className="nr-dot green" />
              <span className="muted" style={{ marginLeft: 8, fontSize: "0.8rem" }}>route-query.ts</span>
            </div>
            <pre className="nr-code-pre">{`const res = await fetch("/api/query/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query: "What is 18% of 2,450 plus 130?",
    mode: "adaptive",
    budget: { max_cost_units: 5.0, max_escalations: 2 }
  }),
});
// -> Tier M · 39.4 ms · 0.3400 RCU · VERIFIED (mock)`}</pre>
          </div>
        </div>
      </section>

      {/* FINAL CTA */}
      <section className="nr-final-cta card">
        <h2>Make every AI request smarter.</h2>
        <p className="muted">One intelligent route. The right model. Auditable inference.</p>
        <button className="nr-btn-primary" onClick={() => onLaunchConsole("playground")}>
          Start Building with NeuroRoute →
        </button>
      </section>

      {/* FOOTER */}
      <footer className="nr-footer">
        <div className="nr-footer-brand">
          <span className="nr-logo-n">N</span> NeuroRoute
        </div>
        <div className="nr-footer-links">
          <button type="button" onClick={() => onLaunchConsole("playground")}>Playground</button>
          <button type="button" onClick={() => onLaunchConsole("compare")}>Compare</button>
          <button type="button" onClick={() => onLaunchConsole("workload-lab")}>Workload Lab</button>
          <button type="button" onClick={() => onLaunchConsole("policy-intelligence")}>Policy Intelligence</button>
          <button type="button" onClick={() => onLaunchConsole("reliability-center")}>Benchmarks</button>
        </div>
        <div className="muted" style={{ fontSize: "0.82rem" }}>
          Offline/Mock MVP · Standalone Workers Demo
        </div>
      </footer>
    </div>
  );
}

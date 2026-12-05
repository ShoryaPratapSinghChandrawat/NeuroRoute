import { useEffect, useState } from "react";
import { fetchHealth } from "./api";
import { Neural3DBackground } from "./components/Neural3DBackground";
import { ComparePage } from "./pages/ComparePage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { LandingPage } from "./pages/LandingPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { PolicyIntelligencePage } from "./pages/PolicyIntelligencePage";
import { ReliabilityCenterPage } from "./pages/ReliabilityCenterPage";
import { RolloutControlCenterPage } from "./pages/RolloutControlCenterPage";
import { RouterLabPage } from "./pages/RouterLabPage";
import { RunsPage } from "./pages/RunsPage";
import { WorkloadLabPage } from "./pages/WorkloadLabPage";
import type { HealthResponse } from "./types";

type Tab =
  | "platform"
  | "playground"
  | "compare"
  | "workload-lab"
  | "policy-intelligence"
  | "rollout-control"
  | "reliability-center"
  | "evaluation"
  | "router-lab"
  | "runs";

export function App() {
  const [tab, setTab] = useState<Tab>("platform");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch((err: Error) => setHealthError(err.message || "Backend health check failed."));
  }, []);

  return (
    <>
      <Neural3DBackground />
      <div className="app-shell">
        <header className="topbar">
          <div className="row">
            <button
              type="button"
              className="nr-brand-btn"
              onClick={() => setTab("platform")}
            >
              <span className="nr-logo-n">N</span>
              <span className="brand">NeuroRoute</span>
            </button>
            <span className="badge badge-warn">
              Mode: {String(health?.provider_mode || "mock").toUpperCase()}
            </span>
          </div>
          <nav className="nav" aria-label="Primary navigation">
            <button
              className={tab === "platform" ? "active" : ""}
              onClick={() => setTab("platform")}
            >
              Platform
            </button>
            <button
              className={tab === "playground" ? "active" : ""}
              onClick={() => setTab("playground")}
            >
              Playground
            </button>
          <button className={tab === "compare" ? "active" : ""} onClick={() => setTab("compare")}>
            Compare
          </button>
          <button
            className={tab === "workload-lab" ? "active" : ""}
            onClick={() => setTab("workload-lab")}
          >
            Workload Lab
          </button>
          <button
            className={tab === "policy-intelligence" ? "active" : ""}
            onClick={() => setTab("policy-intelligence")}
          >
            Policy Intelligence
          </button>
          <button
            className={tab === "rollout-control" ? "active" : ""}
            onClick={() => setTab("rollout-control")}
          >
            Rollout Control Center
          </button>
          <button
            className={tab === "reliability-center" ? "active" : ""}
            onClick={() => setTab("reliability-center")}
          >
            Reliability Center
          </button>
          <button
            className={tab === "evaluation" ? "active" : ""}
            onClick={() => setTab("evaluation")}
          >
            Evaluation
          </button>
          <button
            className={tab === "router-lab" ? "active" : ""}
            onClick={() => setTab("router-lab")}
          >
            Router Lab
          </button>
          <button className={tab === "runs" ? "active" : ""} onClick={() => setTab("runs")}>
            Runs
          </button>
        </nav>
      </header>

      {healthError && (
        <div className="error-box">
          Backend <code>/api/health</code> unreachable: {healthError}
        </div>
      )}

      {tab === "platform" && <LandingPage onLaunchConsole={(t) => setTab(t || "playground")} />}
      {tab === "playground" && <PlaygroundPage health={health} />}
      {tab === "compare" && <ComparePage health={health} />}
      {tab === "workload-lab" && <WorkloadLabPage health={health} />}
      {tab === "policy-intelligence" && <PolicyIntelligencePage health={health} />}
      {tab === "rollout-control" && <RolloutControlCenterPage health={health} />}
      {tab === "reliability-center" && <ReliabilityCenterPage />}
      {tab === "evaluation" && <EvaluationPage />}
      {tab === "router-lab" && <RouterLabPage health={health} />}
      {tab === "runs" && <RunsPage />}
      </div>
    </>
  );
}

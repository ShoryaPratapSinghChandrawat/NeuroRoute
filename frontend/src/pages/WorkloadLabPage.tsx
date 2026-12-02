import { useEffect, useMemo, useState } from "react";
import {
  createWorkloadCollection,
  fetchReplayRun,
  fetchReplayRuns,
  fetchWorkloadCollections,
  previewWorkloadImport,
  runWorkloadReplay,
  seedSampleWorkloadCollection,
  workloadExportUrl,
} from "../api";
import type {
  HealthResponse,
  ReplayRunDetail,
  ReplayRunSummary,
  RouteMode,
  WorkloadCollectionSummary,
  WorkloadImportPreviewResponse,
} from "../types";
import {
  SUPPORTED_REPLAY_MODES,
  executionKindLabel,
  formatMetricOrUnavailable,
  formatPassRate,
  groupOutcomesByWorkload,
  summarizeValidationPreview,
  validateReplaySelection,
} from "../workloadHelpers";

const DEFAULT_JSONL_PLACEHOLDER = `{"workload_id":"wk-01","category":"general_faq","messages":[{"role":"user","content":"What is the capital of France?"}],"expected_answer":"Paris","evaluation_criteria":{"grader":"exact","expected":"Paris"}}
{"workload_id":"wk-02","category":"system_design","messages":[{"role":"user","content":"Explain TCP vs UDP in two sentences."}]}`;

export function WorkloadLabPage({ health }: { health: HealthResponse | null }) {
  const [collections, setCollections] = useState<WorkloadCollectionSummary[]>([]);
  const [privacyNotice, setPrivacyNotice] = useState<string>(
    "Remove personal, confidential, or regulated information (PII/PHI/secrets) before importing.",
  );
  const [selectedCollectionId, setSelectedCollectionId] = useState<string | null>(null);
  const [loadingCollections, setLoadingCollections] = useState<boolean>(true);
  const [pageError, setPageError] = useState<string | null>(null);

  // Import & preview state
  const [importName, setImportName] = useState<string>("");
  const [importDescription, setImportDescription] = useState<string>("");
  const [jsonlText, setJsonlText] = useState<string>("");
  const [preview, setPreview] = useState<WorkloadImportPreviewResponse | null>(null);
  const [validating, setValidating] = useState<boolean>(false);
  const [savingCollection, setSavingCollection] = useState<boolean>(false);
  const [importMessage, setImportMessage] = useState<string | null>(null);

  // Replay configuration & execution state
  const [selectedModes, setSelectedModes] = useState<RouteMode[]>(["adaptive", "fixed_large"]);
  const [replaying, setReplaying] = useState<boolean>(false);
  const [replayError, setReplayError] = useState<string | null>(null);

  // Replay results & history state
  const [replayHistory, setReplayHistory] = useState<ReplayRunSummary[]>([]);
  const [activeReplay, setActiveReplay] = useState<ReplayRunDetail | null>(null);
  const [loadingReplayDetail, setLoadingReplayDetail] = useState<boolean>(false);
  const [inspectedWorkloadId, setInspectedWorkloadId] = useState<string | null>(null);

  async function refreshAll() {
    setLoadingCollections(true);
    setPageError(null);
    try {
      const [colRes, repRes] = await Promise.all([fetchWorkloadCollections(), fetchReplayRuns()]);
      setCollections(colRes.collections);
      if (colRes.privacy_notice) {
        setPrivacyNotice(colRes.privacy_notice);
      }
      setReplayHistory(repRes.replays);
      if (!selectedCollectionId && colRes.collections.length > 0) {
        setSelectedCollectionId(colRes.collections[0].collection_id);
      }
    } catch (err) {
      setPageError((err as Error).message || "Failed to load Workload Lab data.");
    } finally {
      setLoadingCollections(false);
    }
  }

  useEffect(() => {
    void refreshAll();
  }, []);

  async function handleSeedSample() {
    setPageError(null);
    try {
      const sample = await seedSampleWorkloadCollection();
      await refreshAll();
      setSelectedCollectionId(sample.collection_id);
      setImportMessage(`Loaded sample collection "${sample.name}" (${sample.record_count} items).`);
    } catch (err) {
      setPageError((err as Error).message || "Failed to load sample collection.");
    }
  }

  async function handlePreview() {
    if (!jsonlText.trim()) {
      setPageError("Paste JSONL workload records before previewing.");
      return;
    }
    setValidating(true);
    setPageError(null);
    setImportMessage(null);
    try {
      const res = await previewWorkloadImport(jsonlText);
      setPreview(res);
    } catch (err) {
      setPageError((err as Error).message || "Validation preview failed.");
    } finally {
      setValidating(false);
    }
  }

  async function handleSaveCollection() {
    if (!importName.trim()) {
      setPageError("Enter a collection name before saving.");
      return;
    }
    setSavingCollection(true);
    setPageError(null);
    setImportMessage(null);
    try {
      const created = await createWorkloadCollection({
        name: importName.trim(),
        description: importDescription.trim(),
        jsonl_text: jsonlText,
      });
      await refreshAll();
      setSelectedCollectionId(created.collection_id);
      setImportName("");
      setImportDescription("");
      setJsonlText("");
      setPreview(null);
      setImportMessage(
        `Saved collection "${created.name}" (${created.record_count} workloads, hash ${created.content_sha256.slice(0, 12)}).`,
      );
    } catch (err) {
      setPageError((err as Error).message || "Failed to save workload collection.");
    } finally {
      setSavingCollection(false);
    }
  }

  function toggleMode(mode: RouteMode) {
    setSelectedModes((prev) =>
      prev.includes(mode) ? prev.filter((m) => m !== mode) : [...prev, mode],
    );
  }

  async function handleRunReplay() {
    const validationErr = validateReplaySelection(selectedCollectionId, selectedModes);
    if (validationErr) {
      setReplayError(validationErr);
      return;
    }
    setReplaying(true);
    setReplayError(null);
    try {
      const detail = await runWorkloadReplay({
        collection_id: selectedCollectionId!,
        candidate_modes: selectedModes,
      });
      setActiveReplay(detail);
      const firstId = detail.outcomes[0]?.workload_id ?? null;
      setInspectedWorkloadId(firstId);
      const repRes = await fetchReplayRuns();
      setReplayHistory(repRes.replays);
    } catch (err) {
      setReplayError((err as Error).message || "Replay execution failed.");
    } finally {
      setReplaying(false);
    }
  }

  async function handleSelectHistoryRun(replayId: string) {
    setLoadingReplayDetail(true);
    setReplayError(null);
    try {
      const detail = await fetchReplayRun(replayId);
      setActiveReplay(detail);
      setInspectedWorkloadId(detail.outcomes[0]?.workload_id ?? null);
    } catch (err) {
      setReplayError((err as Error).message || "Failed to load replay run.");
    } finally {
      setLoadingReplayDetail(false);
    }
  }

  const groupedWorkloads = useMemo(
    () => (activeReplay ? groupOutcomesByWorkload(activeReplay) : []),
    [activeReplay],
  );

  const inspectedGroup = useMemo(
    () => groupedWorkloads.find((g) => g.workload_id === inspectedWorkloadId) ?? null,
    [groupedWorkloads, inspectedWorkloadId],
  );

  return (
    <main className="page-grid">
      <section className="card">
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2>Workload Lab</h2>
            <p className="muted">
              Import sanitized JSONL workloads, replay them across routing strategies, and compare
              recorded evidence.
            </p>
          </div>
          <div className="row" style={{ gap: 8 }}>
            <span className="badge badge-warn">
              Execution:{" "}
              {String(health?.provider_mode || "mock") === "mock"
                ? "SIMULATED (MOCK)"
                : String(health?.provider_mode).toUpperCase()}
            </span>
            <button onClick={handleSeedSample}>Load Built-in Sample Collection</button>
          </div>
        </div>

        <div className="disclaimer-bar" style={{ marginTop: 12 }}>
          <strong>Privacy notice:</strong> {privacyNotice}
        </div>

        {pageError && (
          <div className="error-box" style={{ marginTop: 12 }}>
            {pageError}
          </div>
        )}
        {importMessage && (
          <div className="badge badge-ok" style={{ marginTop: 12, display: "inline-block" }}>
            {importMessage}
          </div>
        )}
      </section>

      {/* Step 1: Collections */}
      <section className="card">
        <h3>1. Workload Collections</h3>
        {loadingCollections ? (
          <p className="muted">Loading collections...</p>
        ) : collections.length === 0 ? (
          <p className="muted">
            No collections saved yet. Click <strong>Load Built-in Sample Collection</strong> above
            or import JSONL records below.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Select</th>
                  <th>Name</th>
                  <th>Records</th>
                  <th>Hash</th>
                  <th>Created</th>
                  <th>Export</th>
                </tr>
              </thead>
              <tbody>
                {collections.map((c) => (
                  <tr key={c.collection_id}>
                    <td>
                      <input
                        type="radio"
                        name="selected-collection"
                        checked={selectedCollectionId === c.collection_id}
                        onChange={() => setSelectedCollectionId(c.collection_id)}
                      />
                    </td>
                    <td>
                      <strong>{c.name}</strong> {c.is_sample && <span className="badge">Sample</span>}
                      {c.description && <div className="muted">{c.description}</div>}
                    </td>
                    <td>{c.record_count}</td>
                    <td>
                      <code>{c.content_sha256.slice(0, 12)}</code>
                    </td>
                    <td>{c.created_at.slice(0, 19).replace("T", " ")}</td>
                    <td>
                      <a href={workloadExportUrl(c.collection_id)} download>
                        Export JSONL
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Step 2: Import & Preview */}
      <section className="card">
        <h3>2. Import &amp; Validate JSONL Workloads</h3>
        <div className="row" style={{ gap: 12, flexWrap: "wrap", marginBottom: 8 }}>
          <input
            type="text"
            placeholder="Collection name (e.g. Support Triage Q4)"
            value={importName}
            onChange={(e) => setImportName(e.target.value)}
            style={{ flex: 1, minWidth: 220 }}
          />
          <input
            type="text"
            placeholder="Optional description"
            value={importDescription}
            onChange={(e) => setImportDescription(e.target.value)}
            style={{ flex: 1, minWidth: 220 }}
          />
        </div>
        <textarea
          rows={6}
          style={{ width: "100%", fontFamily: "monospace" }}
          placeholder={DEFAULT_JSONL_PLACEHOLDER}
          value={jsonlText}
          onChange={(e) => setJsonlText(e.target.value)}
        />
        <div className="row" style={{ gap: 8, marginTop: 8 }}>
          <button onClick={handlePreview} disabled={validating}>
            {validating ? "Validating..." : "Validate & Preview"}
          </button>
          <button
            onClick={handleSaveCollection}
            disabled={savingCollection || !preview?.can_import}
          >
            {savingCollection ? "Saving..." : "Save Collection"}
          </button>
        </div>

        {preview && (
          <div style={{ marginTop: 12 }}>
            <p>
              <strong>{summarizeValidationPreview(preview)}</strong>
            </p>
            {preview.issues.length > 0 && (
              <div className="error-box">
                <strong>Validation Errors ({preview.issues.length})</strong>
                <ul>
                  {preview.issues.map((iss, idx) => (
                    <li key={`${iss.line}-${idx}`}>
                      Line {iss.line} [{iss.code}]: {iss.message}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {preview.valid_records.length > 0 && (
              <div className="table-wrap" style={{ marginTop: 8 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Workload ID</th>
                      <th>Category</th>
                      <th>Messages</th>
                      <th>Grader</th>
                    </tr>
                  </thead>
                  <tbody>
                    {preview.valid_records.slice(0, 10).map((r) => (
                      <tr key={r.workload_id}>
                        <td>
                          <code>{r.workload_id}</code>
                        </td>
                        <td>{r.category}</td>
                        <td>{r.messages[r.messages.length - 1]?.content.slice(0, 80)}</td>
                        <td>{r.evaluation_criteria?.grader ?? (r.expected_answer ? "exact" : "None")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Step 3: Replay Configuration */}
      <section className="card">
        <h3>3. Configure &amp; Run Replay</h3>
        <div className="row" style={{ flexWrap: "wrap", gap: 12, marginBottom: 12 }}>
          {SUPPORTED_REPLAY_MODES.map((m) => (
            <label key={m.mode} style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                checked={selectedModes.includes(m.mode)}
                onChange={() => toggleMode(m.mode)}
              />
              <span>
                <strong>{m.label}</strong>
              </span>
            </label>
          ))}
        </div>
        <button onClick={handleRunReplay} disabled={replaying}>
          {replaying ? "Running Replay..." : "Run Replay Comparison"}
        </button>
        {replayError && (
          <div className="error-box" style={{ marginTop: 10 }}>
            {replayError}
          </div>
        )}
      </section>

      {/* Step 4: Comparison Results */}
      {loadingReplayDetail && (
        <section className="card">
          <p className="muted">Loading replay run details...</p>
        </section>
      )}

      {activeReplay && (
        <section className="card">
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <h3>4. Comparison Results — {activeReplay.collection_name}</h3>
            <span className="badge badge-warn">
              {executionKindLabel(activeReplay.execution_kind)}
            </span>
          </div>
          <p className="muted">
            Replay ID: <code>{activeReplay.replay_id}</code> · Collection Hash:{" "}
            <code>{activeReplay.collection_hash.slice(0, 12)}</code> · Status:{" "}
            <strong>{activeReplay.status}</strong> · Workloads: {activeReplay.workload_count}
          </p>

          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table>
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Succeeded / Failed</th>
                  <th>Mean Latency (sim ms)</th>
                  <th>Tokens (in / out)</th>
                  <th>Total Relative Cost Units</th>
                  <th>Abstentions</th>
                  <th>Escalations / Fallbacks</th>
                  <th>Grader Pass Rate</th>
                </tr>
              </thead>
              <tbody>
                {activeReplay.candidate_summaries.map((s) => (
                  <tr key={s.candidate_mode}>
                    <td>
                      <strong>{s.candidate_mode}</strong>
                    </td>
                    <td>
                      {s.succeeded} / {s.failed}
                    </td>
                    <td>{formatMetricOrUnavailable(s.mean_latency_ms, " ms", 1)}</td>
                    <td>
                      {s.total_tokens_in} / {s.total_tokens_out}
                    </td>
                    <td>{formatMetricOrUnavailable(s.total_relative_cost_units, " RCU", 4)}</td>
                    <td>{s.abstention_count}</td>
                    <td>
                      {s.escalation_count} / {s.fallback_count}
                    </td>
                    <td>{formatPassRate(s)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Step 5: Per-Workload Inspector */}
          <h4 style={{ marginTop: 18 }}>5. Inspect Individual Workloads</h4>
          <div className="row" style={{ gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
            {groupedWorkloads.map((g) => (
              <button
                key={g.workload_id}
                className={inspectedWorkloadId === g.workload_id ? "active" : ""}
                onClick={() => setInspectedWorkloadId(g.workload_id)}
              >
                {g.workload_id} ({g.category})
              </button>
            ))}
          </div>

          {inspectedGroup && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Status</th>
                    <th>Tiers / Models</th>
                    <th>Latency</th>
                    <th>Cost (RCU)</th>
                    <th>Abstained</th>
                    <th>Grade</th>
                    <th>Answer / Error</th>
                  </tr>
                </thead>
                <tbody>
                  {inspectedGroup.items.map((item) => (
                    <tr key={`${item.workload_id}-${item.candidate_mode}`}>
                      <td>
                        <strong>{item.candidate_mode}</strong>
                      </td>
                      <td>{item.status}</td>
                      <td>
                        {item.resolved_tiers.join(", ") || "—"}
                        {item.resolved_models.length > 0 && (
                          <div className="muted">{item.resolved_models.join(", ")}</div>
                        )}
                      </td>
                      <td>{formatMetricOrUnavailable(item.latency_ms, " ms", 1)}</td>
                      <td>{formatMetricOrUnavailable(item.relative_cost_units, " RCU", 4)}</td>
                      <td>{item.abstained ? item.abstention_reason || "Yes" : "No"}</td>
                      <td>
                        {item.grade
                          ? `${item.grade.passed ? "PASS" : "FAIL"} (${item.grade.grader})`
                          : "Unavailable"}
                      </td>
                      <td>
                        {item.status === "failed" ? (
                          <span className="error-text">
                            [{item.error_code}] {item.error_message}
                          </span>
                        ) : (
                          <span>{item.answer}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Historical Replay Runs */}
      <section className="card">
        <h3>Historical Replay Runs</h3>
        {replayHistory.length === 0 ? (
          <p className="muted">No persisted replay runs yet. Run a replay above to save results.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Replay ID</th>
                  <th>Collection</th>
                  <th>Strategies</th>
                  <th>Execution</th>
                  <th>Status</th>
                  <th>Created</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {replayHistory.map((r) => (
                  <tr key={r.replay_id}>
                    <td>
                      <code>{r.replay_id}</code>
                    </td>
                    <td>{r.collection_name}</td>
                    <td>{r.candidate_modes.join(", ")}</td>
                    <td>{r.execution_kind === "simulated_mock" ? "Simulated (Mock)" : "Live"}</td>
                    <td>{r.status}</td>
                    <td>{r.created_at.slice(0, 19).replace("T", " ")}</td>
                    <td>
                      <button onClick={() => handleSelectHistoryRun(r.replay_id)}>Open</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}

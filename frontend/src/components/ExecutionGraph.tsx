import { useState } from "react";
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { TraceNode } from "../types";

interface Props {
  trace: TraceNode[];
  escalations?: Array<Record<string, unknown>>;
  height?: number;
  showMiniMap?: boolean;
}

const TYPE_COLORS: Record<string, string> = {
  generate: "#0284c7",
  verify: "#7c3aed",
  retrieve: "#0d9488",
  tool: "#d97706",
  vision_extract: "#db2777",
  escalate: "#dc2626",
};

const STATUS_BORDER: Record<string, string> = {
  pending: "2px dashed #94a3b8",
  running: "2px solid #38bdf8",
  done: "2px solid #22c55e",
  failed: "2px solid #ef4444",
  skipped: "2px dotted #64748b",
};

export function ExecutionGraph({
  trace,
  escalations = [],
  height = 260,
  showMiniMap = true,
}: Props) {
  const [selected, setSelected] = useState<TraceNode | null>(null);

  if (!trace || trace.length === 0) {
    return <div className="muted">No execution graph nodes recorded yet.</div>;
  }

  const nodes: Node[] = trace.map((t, idx) => {
    const isEsc = idx > 0 && t.type === "generate" && trace.slice(0, idx).some((p) => p.type === "generate");
    const status = t.status || "done";
    const bg = isEsc ? "#7f1d1d" : TYPE_COLORS[t.type] || "#334155";
    const border = isEsc ? "3px solid #f59e0b" : STATUS_BORDER[status] || STATUS_BORDER.done;

    return {
      id: `${t.node_id}-${idx}`,
      position: { x: idx * 210, y: isEsc ? 95 : 25 },
      data: {
        label: (
          <div style={{ textAlign: "left", fontSize: 12 }}>
            <div style={{ fontWeight: 700 }}>
              {isEsc ? "ESCALATED: " : ""}
              {t.node_id} ({t.type})
            </div>
            <div>{t.component}</div>
            <div style={{ opacity: 0.85, fontSize: 11 }}>
              status: {status} | {t.cost_units !== undefined ? `${t.cost_units.toFixed(4)} CU` : "—"}
            </div>
          </div>
        ),
        traceNode: t,
      },
      style: {
        background: bg,
        color: "#f8fafc",
        border,
        borderRadius: 8,
        padding: 8,
        width: 185,
      },
    };
  });

  const edges: Edge[] = trace.slice(1).map((t, idx) => {
    const isEsc = t.type === "generate" && trace.slice(0, idx + 1).some((p) => p.type === "generate");
    return {
      id: `e-${idx}-${idx + 1}`,
      source: `${trace[idx].node_id}-${idx}`,
      target: `${t.node_id}-${idx + 1}`,
      animated: isEsc,
      label: isEsc ? "escalate" : undefined,
      style: isEsc ? { stroke: "#f59e0b", strokeWidth: 2.5, strokeDasharray: "5 3" } : { stroke: "#94a3b8" },
      markerEnd: { type: MarkerType.ArrowClosed, color: isEsc ? "#f59e0b" : "#94a3b8" },
    };
  });

  return (
    <div>
      <div style={{ height, border: "1px solid var(--border)", borderRadius: 8, background: "#0b1220" }}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          onNodeClick={(_, node) => {
            const tn = (node.data as { traceNode?: TraceNode }).traceNode ?? null;
            setSelected(tn);
          }}
        >
          <Background color="#334155" gap={18} />
          {showMiniMap && <MiniMap nodeColor="#38bdf8" maskColor="rgba(15, 23, 42, 0.7)" />}
          <Controls />
        </ReactFlow>
      </div>

      <div className="muted" style={{ marginTop: 6 }}>
        Click any node for details (provider, resolved model/family, tokens, cost, original vs actual latency).
        {escalations.length > 0 && ` Escalation hops: ${escalations.length}.`}
      </div>

      {selected && (() => {
        const provider = selected.provider ?? selected.detail?.provider ?? "local";
        const modelText = selected.resolved_model_id
          ? `${selected.resolved_model_id}${
              selected.resolved_model_family ? ` (${selected.resolved_model_family})` : ""
            }`
          : String(selected.detail?.model || selected.component);
        const tokIn = selected.tokens_in ?? selected.detail?.tokens_in;
        const tokOut = selected.tokens_out ?? selected.detail?.tokens_out;
        const origMs = selected.original_inference_latency_ms ?? selected.latency_ms;
        const wallMs = selected.node_wall_clock_ms ?? selected.detail?.wall_clock_ms;

        return (
          <div className="card" style={{ marginTop: 8, background: "#0f172a" }}>
            <strong>
              Node Detail: {selected.node_id} ({selected.type} — {selected.component})
            </strong>
            <div className="row" style={{ marginTop: 6 }}>
              <span className="badge">Status: {selected.status || "done"}</span>
              <span className="badge">Provider: {String(provider)}</span>
              <span className="badge">Model / Family: {modelText}</span>
              <span className="badge">
                Tokens: {tokIn !== undefined ? String(tokIn) : "—"} in /{" "}
                {tokOut !== undefined ? String(tokOut) : "—"} out
              </span>
              <span className="badge">
                Cost: {selected.cost_units !== undefined ? `${selected.cost_units.toFixed(4)} CU` : "—"}
              </span>
              <span className="badge">
                Original vs Actual Latency:{" "}
                {origMs !== undefined ? `${Number(origMs).toFixed(1)} ms` : "—"} /{" "}
                {wallMs !== undefined ? `${Number(wallMs).toFixed(1)} ms` : "—"}
              </span>
            </div>
          </div>
        );
      })()}
    </div>
  );
}

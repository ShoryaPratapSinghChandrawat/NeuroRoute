import type {
  CompareResponse,
  EvalResultsResponse,
  HealthResponse,
  QueryResponse,
  RouteMode,
  RunSummary,
  StreamEvent,
} from "./types";

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string; message?: string };
      msg = body.detail || body.message || msg;
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchEvalResults(): Promise<EvalResultsResponse> {
  const res = await fetch("/api/eval/results");
  return parseJsonOrThrow<EvalResultsResponse>(res);
}

export async function fetchRuns(limit = 50): Promise<{ runs: RunSummary[] }> {
  const res = await fetch(`/api/runs?limit=${limit}`);
  return parseJsonOrThrow<{ runs: RunSummary[] }>(res);
}

export async function fetchComponents(): Promise<{ components: Array<Record<string, unknown>> }> {
  const res = await fetch("/api/components");
  return parseJsonOrThrow<{ components: Array<Record<string, unknown>> }>(res);
}

export async function postCompare(
  query: string,
  baselineMode: RouteMode = "fixed_large",
): Promise<CompareResponse> {
  const res = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, baseline_mode: baselineMode }),
  });
  return parseJsonOrThrow<CompareResponse>(res);
}

export async function postForcedEscalationDemo(query: string): Promise<QueryResponse> {
  const res = await fetch("/api/demo/forced_escalation", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  return parseJsonOrThrow<QueryResponse>(res);
}

/**
 * SPEC 12J: Stream SSE over POST using fetch() + ReadableStream reader + AbortController.
 * Never uses EventSource.
 */
export async function streamQuery(
  payload: {
    query: string;
    mode: RouteMode;
    image_base64?: string;
    image_mime_type?: string;
  },
  onEvent: (ev: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    let msg = `Stream failed (HTTP ${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string; message?: string };
      msg = errBody.detail || errBody.message || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  if (!res.body) {
    throw new Error("Streaming response body unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const rawBlock of parts) {
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        const rawData = dataLines.join("\n");
        try {
          onEvent({ event: eventName, data: JSON.parse(rawData) as Record<string, unknown> });
        } catch {
          onEvent({ event: eventName, data: { raw: rawData } });
        }
      }
    }
  }
}

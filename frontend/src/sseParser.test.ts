import { describe, expect, it } from "vitest";
import { parseSseStream } from "./sseParser";
import type { StreamEvent } from "./types";

function makeStreamReader(chunks: Uint8Array[]): ReadableStreamDefaultReader<Uint8Array> {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) controller.enqueue(c);
      controller.close();
    },
  });
  return stream.getReader();
}

describe("parseSseStream (SPEC 12J)", () => {
  it("handles partial-chunk framing across chunk boundaries", async () => {
    const enc = new TextEncoder();
    const c1 = enc.encode('event: step\ndata: {"node_id":"gen_1",');
    const c2 = enc.encode('"type":"generate"}\n\nevent: final\n');
    const c3 = enc.encode('data: {"answer":"Tokyo"}\n\n');

    const events: StreamEvent[] = [];
    await parseSseStream(makeStreamReader([c1, c2, c3]), (ev) => events.push(ev));

    expect(events).toHaveLength(2);
    expect(events[0]).toEqual({ event: "step", data: { node_id: "gen_1", type: "generate" } });
    expect(events[1]).toEqual({ event: "final", data: { answer: "Tokyo" } });
  });

  it("handles a multibyte UTF-8 character split across chunks", async () => {
    const full = new TextEncoder().encode('event: final\ndata: {"text":"Price €29 日本 🚀"}\n\n');
    // Split right in the middle of the 3-byte '€' sequence (0xE2 0x82 0xAC)
    const euroIdx = full.indexOf(0xe2);
    expect(euroIdx).toBeGreaterThan(0);
    const c1 = full.slice(0, euroIdx + 1);
    const c2 = full.slice(euroIdx + 1);

    const events: StreamEvent[] = [];
    await parseSseStream(makeStreamReader([c1, c2]), (ev) => events.push(ev));

    expect(events).toHaveLength(1);
    expect(events[0].event).toBe("final");
    expect(events[0].data.text).toBe("Price €29 日本 🚀");
  });

  it("parses error and final events distinctly", async () => {
    const enc = new TextEncoder();
    const raw = enc.encode(
      'event: error\ndata: {"code":"timeout","message":"Provider timed out"}\n\n' +
        'event: final\ndata: {"abstained":true,"abstention_reason":"verification_unavailable"}\n\n',
    );
    const events: StreamEvent[] = [];
    await parseSseStream(makeStreamReader([raw]), (ev) => events.push(ev));

    expect(events[0]).toEqual({
      event: "error",
      data: { code: "timeout", message: "Provider timed out" },
    });
    expect(events[1]).toEqual({
      event: "final",
      data: { abstained: true, abstention_reason: "verification_unavailable" },
    });
  });

  it("stops cleanly and cancels reader on AbortController abort", async () => {
    const ctrl = new AbortController();
    let cancelled = false;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.enqueue(new TextEncoder().encode('event: step\ndata: {"n":1}\n\n'));
      },
      cancel() {
        cancelled = true;
      },
    });
    const events: StreamEvent[] = [];
    await parseSseStream(
      stream.getReader(),
      (ev) => {
        events.push(ev);
        ctrl.abort();
      },
      ctrl.signal,
    );
    expect(events).toHaveLength(1);
    expect(cancelled).toBe(true);
  });
});

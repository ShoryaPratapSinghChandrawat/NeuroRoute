import type { StreamEvent } from "./types";

/**
 * Parse an SSE ReadableStream chunk-by-chunk using TextDecoder({ stream: true })
 * so partial frames and multibyte UTF-8 sequences split across chunks decode cleanly.
 */
export async function parseSseStream(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  onEvent: (ev: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const emitBlock = (rawBlock: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of rawBlock.split(/\r?\n/)) {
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
  };

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel();
        return;
      }
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const block of parts) {
        if (block.trim()) emitBlock(block);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) emitBlock(buffer);
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // already released
    }
  }
}

import { describe, expect, it } from "vitest";
import { parseSSE, type StreamEvent } from "@/lib/sse";

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(enc.encode(c));
      controller.close();
    },
  });
}

async function collect(chunks: string[]): Promise<StreamEvent[]> {
  const out: StreamEvent[] = [];
  for await (const ev of parseSSE(streamOf(chunks))) out.push(ev);
  return out;
}

describe("parseSSE", () => {
  it("parses events and tolerates blocks split across chunks", async () => {
    const events = await collect([
      'data: {"type":"conversation","id":"abc"}\n\ndata: {"type":"to',
      'ken","content":"Hel"}\n\n',
      'data: {"type":"token","content":"lo"}\n\n',
    ]);
    expect(events).toEqual([
      { type: "conversation", id: "abc" },
      { type: "token", content: "Hel" },
      { type: "token", content: "lo" },
    ]);
  });

  it("skips malformed blocks instead of failing the answer", async () => {
    const events = await collect(['data: {nope\n\n', 'data: {"type":"tool_end","tool":"x"}\n\n']);
    expect(events).toEqual([{ type: "tool_end", tool: "x" }]);
  });

  it("reads a final block that has no trailing blank line", async () => {
    expect(await collect(['data: {"type":"reset"}'])).toEqual([{ type: "reset" }]);
  });
});

import { ApiError } from "@/lib/api";

/** Events sent by POST /api/v1/chat/stream (same vocabulary as the IP Assistant stream). */
export type StreamEvent =
  | { type: "conversation"; id: string }
  | { type: "token"; content: string }
  | { type: "reset" }
  | { type: "replace"; content: string }
  | { type: "tool_start"; tool: string; label: string }
  | { type: "tool_end"; tool: string }
  | { type: "card"; tool: string; text: string }
  | { type: "clarify"; id: string; query: string; options: ClarifyOption[] }
  | { type: "done"; intent: string; tools: string[]; changed: string[]; provider?: string; saved?: string[]; replayed?: boolean }
  | { type: "error"; message: string; retryable?: boolean };

export interface ClarifyOption {
  value: string;
  label: string;
}

/** Turns a byte stream of `data: {json}` blocks into events. Tolerates chunks that split a block anywhere. */
export async function* parseSSE(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let end: number;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const event = toEvent(block);
        if (event) yield event;
      }
      if (done) break;
    }
    const tail = toEvent(buffer);
    if (tail) yield tail;
  } finally {
    reader.releaseLock();
  }
}

function toEvent(block: string): StreamEvent | null {
  const data = block
    .split("\n")
    .filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).trimStart())
    .join("\n");
  if (!data) return null;
  try {
    return JSON.parse(data) as StreamEvent;
  } catch {
    return null; // a malformed block must not break the whole answer
  }
}

/** Opens the chat stream through this app's own proxy (the browser never sees the backend token). */
export async function* streamChat(
  body: { message: string; conversation_id?: string | null; action_id?: string; clarification_id?: string },
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const res = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (res.status === 401 && typeof window !== "undefined") window.location.assign("/login");
  if (!res.ok || !res.body) {
    const payload: unknown = await res.json().catch(() => null);
    const detail = payload && typeof payload === "object" && "detail" in payload ? (payload as { detail: unknown }).detail : payload;
    throw new ApiError(res.status, detail);
  }
  yield* parseSSE(res.body);
}

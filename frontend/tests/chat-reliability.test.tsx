import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWindow } from "@/components/chat/chat-window";

vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams() }));

afterEach(() => vi.restoreAllMocks());

const sse = (...events: object[]) =>
  new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""), {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
const done = (extra: object = {}) => ({ type: "done", intent: "log_meal", tools: [], changed: [], ...extra });
const bodyOf = (spy: { mock: { calls: unknown[][] } }, call: number) =>
  JSON.parse(String((spy.mock.calls[call]?.[1] as RequestInit).body)) as Record<string, unknown>;

function ask(text: string) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ChatWindow />
    </QueryClientProvider>,
  );
  fireEvent.change(screen.getByLabelText("Message"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("ChatWindow reliability", () => {
  it("answers a clarification with the question's id and shows what was saved and who answered", async () => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        sse(
          { type: "conversation", id: "c1" },
          { type: "token", content: "Which chicken?" },
          { type: "clarify", id: "q1", query: "chicken", options: [{ value: "2", label: "Grilled Chicken Breast" }] },
          done({ provider: "offline", saved: ["saved 2 x Plain Roti (lunch)"] }),
        ),
      )
      .mockResolvedValueOnce(sse({ type: "token", content: "Logged." }, done({ provider: "code" })));
    ask("I had 2 rotis and chicken");
    expect(await screen.findByTestId("saved-state")).toHaveTextContent("Plain Roti");
    expect(screen.getByText("Answered by the offline assistant")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Grilled Chicken Breast" }));
    expect(await screen.findByText("Applied by the app (no AI)")).toBeInTheDocument();
    expect(bodyOf(spy, 1)).toMatchObject({ message: "2", clarification_id: "q1", conversation_id: "c1" });
    expect(bodyOf(spy, 1).action_id).not.toBe(bodyOf(spy, 0).action_id);
  });

  it.each([
    ["the server reports a retryable failure", () => Promise.resolve(sse({ type: "error", message: "Nothing was saved.", retryable: true })), "Retry"],
    ["the stream is cut off", () => Promise.resolve(sse({ type: "conversation", id: "c1" })), "Check and retry"],
    ["the network fails", () => Promise.reject(new TypeError("offline")), "Check and retry"],
  ])("retries with the same action id when %s", async (_name, failure, button) => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementationOnce(failure)
      .mockResolvedValueOnce(sse({ type: "token", content: "Logged once." }, done()));
    ask("I had 2 rotis");
    fireEvent.click(await screen.findByRole("button", { name: button }));
    expect(await screen.findByText("Logged once.")).toBeInTheDocument();
    expect(bodyOf(spy, 1).action_id).toBe(bodyOf(spy, 0).action_id);
    expect(screen.getAllByText("I had 2 rotis")).toHaveLength(1);
  });
});

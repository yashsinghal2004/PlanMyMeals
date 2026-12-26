import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWindow } from "@/components/chat/chat-window";

let query = "c=c1";
vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams(query) }));

afterEach(() => {
  query = "c=c1";
  vi.restoreAllMocks();
});

const json = (body: object, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const saved = {
  id: "c1",
  title: "Dinner",
  messages: [
    { role: "user", content: "daal for dinner" },
    { role: "assistant", content: "Which daal?", meta: { provider: "offline" } },
  ],
  question: { type: "clarify", id: "q1", query: "daal", options: [{ value: "1", label: "Dal Tadka" }] },
};

const open = () =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ChatWindow />
    </QueryClientProvider>,
  );

describe("reopening a saved chat", () => {
  it("says it is loading, then offers the unanswered question's choices again", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(json(saved));
    open();
    expect(screen.getByRole("status")).toHaveTextContent("Loading this chat");
    expect(screen.queryByText("What do you want to do?")).not.toBeInTheDocument();
    expect(await screen.findByRole("group", { name: "Which daal?" })).toBeInTheDocument();
  });

  it("keeps the chat and offers another try when loading fails", async () => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(json({ detail: "down" }, 503))
      .mockResolvedValueOnce(json(saved));
    open();
    expect(await screen.findByRole("alert")).toHaveTextContent("couldn’t be loaded");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Which daal?")).toBeInTheDocument();
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("lets New chat leave a chat that failed to load", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(json({ detail: "down" }, 503));
    const client = new QueryClient();
    const tree = () => (
      <QueryClientProvider client={client}>
        <ChatWindow />
      </QueryClientProvider>
    );
    const view = render(tree());
    await screen.findByRole("alert");
    query = "";
    view.rerender(tree());
    expect(await screen.findByText("What do you want to do?")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});

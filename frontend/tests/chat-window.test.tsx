import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWindow } from "@/components/chat/chat-window";

vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams() }));

afterEach(() => vi.restoreAllMocks());

const sse = (...events: object[]) =>
  new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""), {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });

function renderChat() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <ChatWindow />
    </QueryClientProvider>,
  );
}

function ask(text: string) {
  fireEvent.change(screen.getByLabelText("Message"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("ChatWindow", () => {
  it("streams the assistant reply and keeps the conversation id", async () => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        sse(
          { type: "conversation", id: "c1" },
          { type: "tool_start", tool: "log_meal", label: "Logging your meal" },
          { type: "tool_end", tool: "log_meal" },
          { type: "card", tool: "log_meal", text: "Logged **2 rotis** (240 kcal)" },
          { type: "replace", content: "Done." },
          { type: "done", intent: "log_meal", tools: ["log_meal"], changed: ["log_meal"] },
        ),
      );
    renderChat();
    ask("I had 2 rotis");
    expect(await screen.findByText("2 rotis")).toBeInTheDocument(); // the verified card, rendered as markdown
    expect(screen.getByTestId("result-card")).toHaveTextContent("240 kcal");
    expect(screen.getByText("Done.")).toBeInTheDocument();
    expect(screen.getByText("I had 2 rotis")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /today's progress/i })).toHaveAttribute("href", "/dashboard");
    expect(spy.mock.calls[0]?.[0]).toBe("/api/v1/chat/stream");
    expect(JSON.parse(String(spy.mock.calls[0]?.[1]?.body))).toEqual({
      message: "I had 2 rotis",
      conversation_id: null,
      action_id: expect.any(String),
    });
  });

  it("replaces streamed text when the server sends the verified reply", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      sse(
        { type: "token", content: "Your target is 9999 kcal" },
        { type: "replace", content: "Your daily targets: 2255 kcal" },
        { type: "done", intent: "chat", tools: [], changed: [] },
      ),
    );
    renderChat();
    ask("targets?");
    expect(await screen.findByText("Your daily targets: 2255 kcal")).toBeInTheDocument();
    expect(screen.queryByText(/9999/)).not.toBeInTheDocument();
  });

  it("shows a friendly message when rate limited", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ detail: "slow down" }), { status: 429 }));
    renderChat();
    ask("hi");
    await waitFor(() => expect(screen.getByText(/too quickly/i)).toBeInTheDocument());
  });

  it("shows server-side stream errors", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(sse({ type: "error", message: "Something went wrong. Please try again." }));
    renderChat();
    ask("hi");
    expect(await screen.findByText("Something went wrong. Please try again.")).toBeInTheDocument();
  });

  it("keeps Send disabled for empty input and offers one-tap tasks", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValue(sse({ type: "done", intent: "chat", tools: [], changed: [] }));
    renderChat();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /log what i ate/i })); // fills the box, does not send
    expect(screen.getByLabelText("Message")).toHaveValue("I had ");
    expect(spy).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /calories left today/i })); // read-only: sends right away
    await waitFor(() => expect(spy).toHaveBeenCalled());
    expect(JSON.parse(String(spy.mock.calls[0]?.[1]?.body)).message).toBe("How am I doing today?");
  });

  it("ends a reply with one-tap next steps that match what just happened", async () => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () =>
        sse(
          { type: "tool_start", tool: "get_targets", label: "Calculating your targets" },
          { type: "card", tool: "get_targets", text: "Your daily targets: 2071 kcal" },
          { type: "replace", content: "Here are your numbers." },
          { type: "done", intent: "get_targets", tools: ["get_targets"], changed: [] },
        ),
      );
    renderChat();
    ask("my targets?");
    fireEvent.click(await screen.findByRole("button", { name: "Make me a meal plan" }));
    await waitFor(() => expect(spy).toHaveBeenCalledTimes(2));
    expect(JSON.parse(String(spy.mock.calls[1]?.[1]?.body)).message).toBe("Make me a meal plan");
    fireEvent.click(await screen.findByRole("button", { name: "Log what I ate" })); // fills the box, does not send
    expect(screen.getByLabelText("Message")).toHaveValue("I had ");
    expect(spy).toHaveBeenCalledTimes(2);
  });
});

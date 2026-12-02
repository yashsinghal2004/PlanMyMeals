import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWindow } from "@/components/chat/chat-window";

afterEach(() => vi.restoreAllMocks());

function renderChat() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <ChatWindow />
    </QueryClientProvider>,
  );
}

describe("ChatWindow", () => {
  it("sends a message and shows the assistant reply", async () => {
    const spy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(JSON.stringify({ reply: "Logged 2 rotis", intent: "log_meal", data: null }), { status: 200 }));
    renderChat();
    fireEvent.change(screen.getByLabelText("Message"), { target: { value: "I had 2 rotis" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("Logged 2 rotis")).toBeInTheDocument();
    expect(screen.getByText("I had 2 rotis")).toBeInTheDocument();
    expect(spy.mock.calls[0]?.[0]).toBe("/api/v1/chat");
  });

  it("shows a friendly message when rate limited", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ detail: "slow down" }), { status: 429 }));
    renderChat();
    fireEvent.change(screen.getByLabelText("Message"), { target: { value: "hi" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(screen.getByText(/too quickly/i)).toBeInTheDocument());
  });

  it("keeps Send disabled for empty input", () => {
    renderChat();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });
});

"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import type { ChatReply } from "@/lib/types";
import { Button } from "@/components/ui/button";

interface Message {
  id: number;
  role: "user" | "assistant";
  text: string;
  error?: boolean;
  intent?: string;
}

/** Where a reply is best continued visually. */
const FOLLOW_UP: Record<string, { href: string; text: string }> = {
  meal_plan: { href: "/plan", text: "View your plan →" },
  log_meal: { href: "/dashboard", text: "See today's progress →" },
  progress: { href: "/dashboard", text: "Open dashboard →" },
  targets: { href: "/dashboard", text: "Open dashboard →" },
  profile_update: { href: "/profile", text: "Review profile →" },
};

const SUGGESTIONS = [
  "I'm 28, male, 80 kg, 178 cm, moderately active, want to lose weight",
  "Make me a meal plan",
  "I had 2 rotis and dal for lunch",
  "How am I doing today?",
  "A high protein snack",
];

const WELCOME: Message = {
  id: 0,
  role: "assistant",
  text: 'Hi! Tell me about yourself to get your calorie targets, log what you eat, or ask for a meal plan. Type "help" to see everything I can do.',
};

export function ChatWindow() {
  const [messages, setMessages] = useState<Message[]>([WELCOME]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const qc = useQueryClient();

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, busy]);

  function push(role: Message["role"], text: string, error = false, intent?: string) {
    setMessages((m) => [...m, { id: nextId.current++, role, text, error, intent }]);
  }

  async function send(text: string) {
    const message = text.trim();
    if (!message || busy) return;
    push("user", message);
    setInput("");
    setBusy(true);
    try {
      const res = await api<ChatReply>("/chat", { method: "POST", body: JSON.stringify({ message }) });
      push("assistant", res.reply, false, res.intent);
      // Anything the assistant did may change what the other pages show.
      await qc.invalidateQueries();
    } catch (err) {
      const text =
        err instanceof ApiError && err.status === 429
          ? "You're sending messages too quickly. Please wait a moment."
          : err instanceof ApiError
            ? err.message
            : "Something went wrong. Please try again.";
      push("assistant", text, true);
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void send(input);
  }

  return (
    <div className="flex h-[calc(100dvh-10rem)] md:h-[calc(100dvh-9rem)] flex-col rounded-2xl border border-slate-200 bg-white shadow-sm">
      <div className="flex-1 space-y-3 overflow-y-auto p-4" role="log" aria-live="polite" aria-label="Conversation">
        {messages.map((m) => {
          const follow = m.role === "assistant" && !m.error && m.intent ? FOLLOW_UP[m.intent] : undefined;
          return (
            <div key={m.id} className={`pmm-in flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}>
              <p
                className={`max-w-[85%] rounded-2xl px-4 py-2 text-sm whitespace-pre-wrap ${
                  m.role === "user"
                    ? "bg-brand-600 text-on-brand"
                    : m.error
                      ? "bg-red-50 text-red-700"
                      : "bg-slate-100 text-slate-800"
                }`}
              >
                {m.text}
              </p>
              {follow && (
                <Link href={follow.href} className="mt-1 ml-1 text-xs font-medium text-brand-700 hover:underline">
                  {follow.text}
                </Link>
              )}
            </div>
          );
        })}
        {busy && (
          <div className="flex items-center gap-1 px-2" role="status">
            <span className="sr-only">Thinking…</span>
            {[0, 1, 2].map((i) => (
              <span
                key={i}
                aria-hidden
                className="pmm-dot h-2 w-2 rounded-full bg-slate-400"
                style={{ animationDelay: `${i * 0.15}s` }}
              />
            ))}
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="flex gap-2 overflow-x-auto border-t border-slate-100 px-4 pt-3 pb-1 [scrollbar-width:none] sm:flex-wrap">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => void send(s)}
            disabled={busy}
            className="shrink-0 rounded-full border border-slate-200 px-3 py-1.5 text-xs text-slate-600 hover:bg-slate-50 disabled:opacity-50"
          >
            {s.length > 38 ? `${s.slice(0, 36)}…` : s}
          </button>
        ))}
      </div>

      <form onSubmit={onSubmit} className="flex gap-2 p-4">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          maxLength={1000}
          placeholder="Ask anything about your nutrition…"
          aria-label="Message"
          autoComplete="off"
          enterKeyHint="send"
          className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-base text-slate-900 focus:border-brand-600 sm:text-sm"
        />
        <Button type="submit" disabled={busy || !input.trim()}>
          Send
        </Button>
      </form>
      <p className="px-4 pb-3 text-xs text-slate-400">
        General nutrition information, not medical advice. Talk to a doctor or dietitian for health conditions.
      </p>
    </div>
  );
}

"use client";

import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import { streamChat, type ClarifyOption } from "@/lib/sse";
import { newActionId } from "@/lib/ids";
import { suggestionsFor, type Chip } from "@/lib/suggestions";
import { MessageBubble, type ChatMessage } from "@/components/chat/message-bubble";
import { Button } from "@/components/ui/button";

/** The things people come here for, one tap away. `send` runs a read-only question; `fill` pre-fills a sentence to finish. */
const TASKS: {
  title: string;
  hint: string;
  icon: string;
  send?: string;
  fill?: string;
}[] = [
  {
    title: "Calories left today",
    hint: "Your progress so far",
    icon: "📊",
    send: "How am I doing today?",
  },
  {
    title: "Plan my meals",
    hint: "A day that fits your targets",
    icon: "🥗",
    send: "Make me a meal plan",
  },
  {
    title: "Log what I ate",
    hint: "Just type it, like “2 rotis and dal”",
    icon: "✍️",
    fill: "I had ",
  },
  {
    title: "What should I eat next?",
    hint: "Ideas that fit what's left",
    icon: "💡",
    send: "What should I eat next?",
  },
  {
    title: "Set up my profile",
    hint: "Age, weight, height, goal",
    icon: "👤",
    fill: "I'm  years old, male, kg, cm, moderately active, want to lose weight",
  },
  {
    title: "Compare two foods",
    hint: "Side by side nutrition",
    icon: "⚖️",
    fill: "Compare paneer and tofu",
  },
];

interface SavedConversation {
  id: string;
  title: string;
  messages: {
    role: "user" | "assistant";
    content: string;
    meta?: { tools?: string[]; cards?: string[]; provider?: string };
  }[];
  /** A "which one?" still waiting for an answer. */
  question?: ({ id: string; query: string; options: ClarifyOption[] } & Record<string, unknown>) | null;
}

const UNKNOWN_OUTCOME =
  "The connection was interrupted, so I don't know yet whether this was saved. Check below: it will not save twice.";

function unknownOutcome(m: ChatMessage, again: { message: string; actionId: string; clarificationId?: string }): ChatMessage {
  return { ...m, text: UNKNOWN_OUTCOME, cards: [], error: true, streaming: false, retry: { ...again, label: "Check and retry" } };
}

function friendly(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) return "You're sending messages too quickly. Please wait a moment.";
    if (err.status === 409) return "This chat is still answering. Wait for it to finish, then ask again.";
    return err.message;
  }
  return "Something went wrong. Please try again.";
}

export function ChatWindow() {
  const params = useSearchParams();
  const urlId = params.get("c");
  const qc = useQueryClient();

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("Thinking");
  const [loading, setLoading] = useState<"no" | "yes" | "failed">("no"); // fetching a saved chat
  const [attempt, setAttempt] = useState(0);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const askedRef = useRef(false); // ?ask= is sent once
  const idRef = useRef<string | null>(null); // the id the UI currently shows, readable inside async callbacks

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [messages, busy, status]);

  useEffect(() => () => abortRef.current?.abort(), []);

  // /chat?ask=... opens with a question already sent (used by the "next step" card on the Today page).
  const ask = params.get("ask");
  useEffect(() => {
    if (!ask || askedRef.current || urlId) return;
    askedRef.current = true;
    window.history.replaceState(null, "", "/chat");
    void send(ask);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ask, urlId]);

  // The sidebar drives the URL: ?c=<id> opens a saved chat, no id starts a fresh one.
  useEffect(() => {
    if (urlId === idRef.current) return;
    abortRef.current?.abort();
    idRef.current = urlId;
    setBusy(false);
    setMessages([]);
    if (!urlId) {
      setLoading("no");
      return;
    }
    let cancelled = false;
    setLoading("yes");
    api<SavedConversation>(`/conversations/${encodeURIComponent(urlId)}`)
      .then((c) => {
        if (cancelled) return;
        const loaded: ChatMessage[] = c.messages.map((m) => ({
          id: nextId.current++,
          role: m.role,
          text: m.content,
          tools: m.meta?.tools,
          cards: m.meta?.cards,
          provider: m.meta?.provider,
        }));
        const last = loaded[loaded.length - 1];
        if (c.question && last?.role === "assistant") {
          last.question = { id: c.question.id, query: c.question.query, options: c.question.options };
        }
        setMessages(loaded);
        setLoading("no");
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) {
          idRef.current = null;
          setLoading("no");
          window.history.replaceState(null, "", "/chat"); // deleted or never existed
          return;
        }
        setLoading("failed");
      });
    return () => {
      cancelled = true;
    };
  }, [urlId, attempt]);

  const patchLast = useCallback((fn: (m: ChatMessage) => ChatMessage) => {
    setMessages((all) => {
      const last = all[all.length - 1];
      return last ? [...all.slice(0, -1), fn(last)] : all;
    });
  }, []);

  async function send(
    text: string,
    options: { actionId?: string; clarificationId?: string; display?: string; retry?: boolean } = {},
  ) {
    const message = text.trim();
    if (!message || busy || loading !== "no") return;
    const actionId = options.actionId ?? newActionId();
    const again = { message, actionId, clarificationId: options.clarificationId };
    setInput("");
    setBusy(true);
    setStatus("Thinking");
    const reply: ChatMessage = { id: nextId.current++, role: "assistant", text: "", streaming: true, tools: [], cards: [] };
    setMessages((m) =>
      options.retry
        ? [...m.slice(0, -1), reply] // the same send again: replace the failed answer, keep the user's message
        : [...m, { id: nextId.current++, role: "user", text: options.display ?? message }, reply],
    );
    let finished = false;
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const body = {
        message,
        conversation_id: idRef.current,
        action_id: actionId,
        ...(options.clarificationId ? { clarification_id: options.clarificationId } : {}),
      };
      for await (const ev of streamChat(body, controller.signal)) {
        switch (ev.type) {
          case "conversation":
            idRef.current = ev.id;
            window.history.replaceState(null, "", `/chat?c=${encodeURIComponent(ev.id)}`);
            void qc.invalidateQueries({ queryKey: ["conversations"] });
            break;
          case "token":
            patchLast((m) => ({ ...m, text: m.text + ev.content }));
            break;
          case "reset":
            patchLast((m) => ({ ...m, text: "" }));
            break;
          case "replace":
            patchLast((m) => ({ ...m, text: ev.content }));
            break;
          case "tool_start":
            setStatus(ev.label);
            patchLast((m) => ({ ...m, tools: [...(m.tools ?? []), ev.tool] }));
            break;
          case "tool_end":
            setStatus("Thinking");
            break;
          case "card":
            patchLast((m) => ({ ...m, cards: [...(m.cards ?? []), ev.text] }));
            break;
          case "clarify":
            patchLast((m) => ({ ...m, question: { id: ev.id, query: ev.query, options: ev.options } }));
            break;
          case "done":
            finished = true;
            patchLast((m) => ({ ...m, provider: ev.provider, saved: ev.saved }));
            // Anything the assistant did may change what the other pages show.
            if (ev.changed.length) await qc.invalidateQueries();
            else void qc.invalidateQueries({ queryKey: ["conversations"] });
            break;
          case "error":
            finished = true;
            patchLast((m) => ({
              ...m,
              text: ev.message,
              error: true,
              retry: ev.retryable ? { ...again, label: "Retry" } : undefined,
            }));
            break;
        }
      }
      // A stream that ends without "done" was cut off: the server may or may not have saved.
      patchLast((m) => (finished ? { ...m, streaming: false } : unknownOutcome(m, again)));
    } catch (err) {
      if (controller.signal.aborted) {
        patchLast((m) => unknownOutcome(m, again)); // stopped by the user: the server finishes what it started
      } else if (err instanceof ApiError && err.status < 500) {
        const busyNow = err.status === 409 || err.status === 429; // refused before anything ran
        patchLast((m) => ({
          ...m,
          text: friendly(err),
          error: true,
          streaming: false,
          retry: busyNow ? { ...again, label: "Retry" } : undefined,
        }));
      } else {
        patchLast((m) => unknownOutcome(m, again));
      }
    } finally {
      setBusy(false);
    }
  }

  function onChip(chip: Chip) {
    if (chip.send) void send(chip.send);
    else if (chip.fill) {
      setInput(chip.fill);
      inputRef.current?.focus();
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void send(input);
  }

  const empty = messages.length === 0 && loading === "no";
  const last = messages[messages.length - 1];
  const waiting = busy && last?.role === "assistant" && !last.text && !last.cards?.length;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex-1 overflow-y-auto" role="log" aria-live="polite" aria-label="Conversation">
        <div className="mx-auto flex min-h-full max-w-3xl flex-col gap-4 px-4 py-6">
          {loading === "yes" && (
            <p className="my-auto text-center text-sm text-slate-500" role="status">
              Loading this chat…
            </p>
          )}
          {loading === "failed" && (
            <div className="my-auto text-center text-sm text-slate-600" role="alert">
              <p>This chat couldn’t be loaded. Nothing was changed.</p>
              <Button
                type="button"
                variant="secondary"
                className="mt-3"
                onClick={() => {
                  idRef.current = null; // so the effect fetches this chat again
                  setAttempt((n) => n + 1);
                }}
              >
                Try again
              </Button>
            </div>
          )}
          {empty ? (
            <div className="my-auto text-center">
              <h1 className="text-2xl font-semibold tracking-tight">What do you want to do?</h1>
              <p className="mx-auto mt-2 max-w-md text-sm text-slate-500">
                Pick one, or type in your own words. Your numbers always come from your saved profile.
              </p>
              <div className="mx-auto mt-6 grid max-w-xl grid-cols-1 gap-2 text-left sm:grid-cols-2">
                {TASKS.map((t) => (
                  <button
                    key={t.title}
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      if (t.send) void send(t.send);
                      else if (t.fill) {
                        setInput(t.fill);
                        inputRef.current?.focus();
                      }
                    }}
                    className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-3 transition-colors hover:border-brand-300 hover:bg-brand-50 disabled:opacity-50"
                  >
                    <span aria-hidden className="text-xl">
                      {t.icon}
                    </span>
                    <span>
                      <span className="block text-sm font-medium text-slate-800">{t.title}</span>
                      <span className="block text-xs text-slate-500">{t.hint}</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, i) =>
              m.streaming && !m.text && !m.cards?.length ? null : (
                <MessageBubble
                  key={m.id}
                  message={m}
                  chips={i === messages.length - 1 && !busy && m.role === "assistant" ? suggestionsFor(m.tools) : undefined}
                  onChip={onChip}
                  onChoose={
                    i === messages.length - 1 && !busy
                      ? (clarificationId, value, label) => void send(value, { clarificationId, display: label })
                      : undefined
                  }
                  onRetry={
                    i === messages.length - 1 && !busy
                      ? (failed) => void send(failed.retry!.message, { ...failed.retry, retry: true })
                      : undefined
                  }
                  onFeedback={
                    i === messages.length - 1 && !busy && m.role === "assistant" && idRef.current
                      ? (rating) =>
                          void api(`/conversations/${idRef.current}/feedback`, {
                            method: "POST",
                            body: JSON.stringify({ rating }),
                          }).catch(() => undefined)
                      : undefined
                  }
                />
              ),
            )
          )}
          {waiting && (
            <div className="flex items-center gap-2 px-2 text-xs text-slate-500" role="status">
              <span className="flex gap-1" aria-hidden>
                {[0, 1, 2].map((i) => (
                  <span key={i} className="pmm-dot h-2 w-2 rounded-full bg-slate-400" style={{ animationDelay: `${i * 0.15}s` }} />
                ))}
              </span>
              {status}…
            </div>
          )}
          <div ref={endRef} />
        </div>
      </div>

      <div className="border-t border-slate-200 bg-app">
        <form onSubmit={onSubmit} className="mx-auto flex max-w-3xl gap-2 px-4 pt-3">
          <input
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            maxLength={1000}
            placeholder="Ask anything about your nutrition…"
            aria-label="Message"
            autoComplete="off"
            enterKeyHint="send"
            className="flex-1 rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-base text-slate-900 focus:border-brand-600 sm:text-sm"
          />
          {busy ? (
            <Button type="button" variant="secondary" onClick={() => abortRef.current?.abort()}>
              Stop
            </Button>
          ) : (
            <Button type="submit" disabled={!input.trim() || loading !== "no"}>
              Send
            </Button>
          )}
        </form>
        <p className="mx-auto max-w-3xl px-4 pt-2 pb-3 text-xs text-slate-400">
          General nutrition information, not medical advice. Talk to a doctor or dietitian for health conditions.
        </p>
      </div>
    </div>
  );
}

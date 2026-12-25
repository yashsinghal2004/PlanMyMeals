"use client";

import Link from "next/link";
import { useState } from "react";
import { Markdown } from "@/components/markdown";
import type { Chip } from "@/lib/suggestions";
import type { ClarifyOption } from "@/lib/sse";

export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  text: string;
  error?: boolean;
  streaming?: boolean;
  tools?: string[];
  /** Verified results of tools (targets, plans, logs...), built by code on the server, shown apart from the model's words. */
  cards?: string[];
  /** Who produced the answer: "agent:<model>", "offline", "offline-fallback" or "code". */
  provider?: string;
  /** What this turn actually wrote, according to the server. */
  saved?: string[];
  question?: { id: string; query: string; options: ClarifyOption[] };
  /** Set when the send can be repeated safely: the same action id never saves twice. */
  retry?: { message: string; actionId: string; clarificationId?: string; label: string };
}

export function providerLabel(provider: string): string {
  if (provider === "offline") return "Answered by the offline assistant";
  if (provider === "offline-fallback") return "AI unavailable: answered by the offline assistant";
  if (provider === "code") return "Applied by the app (no AI)";
  if (provider.startsWith("agent:")) return `Answered by AI model ${provider.slice(6)}`;
  return "";
}

/** Where a reply is best continued visually, keyed by the tool that produced it. */
const FOLLOW_UP: Record<string, { href: string; text: string }> = {
  make_meal_plan: { href: "/plan", text: "View your plan →" },
  log_meal: { href: "/dashboard", text: "See today's progress →" },
  undo_last_log: { href: "/dashboard", text: "See today's progress →" },
  get_progress: { href: "/dashboard", text: "Open dashboard →" },
  get_targets: { href: "/dashboard", text: "Open dashboard →" },
  update_profile: { href: "/profile", text: "Review profile →" },
};

function followUp(tools: string[] | undefined) {
  for (const tool of [...(tools ?? [])].reverse()) if (FOLLOW_UP[tool]) return FOLLOW_UP[tool];
  return undefined;
}

export function MessageBubble({
  message,
  chips,
  onChip,
  onChoose,
  onRetry,
  onFeedback,
}: {
  message: ChatMessage;
  chips?: Chip[];
  onChip?: (chip: Chip) => void;
  onChoose?: (questionId: string, value: string, label: string) => void;
  onRetry?: (message: ChatMessage) => void;
  onFeedback?: (rating: "up" | "down") => void;
}) {
  const [copied, setCopied] = useState(false);
  const [rated, setRated] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable: ignore */
    }
  }

  if (message.role === "user") {
    return (
      <div className="pmm-in flex justify-end">
        <p className="max-w-[85%] rounded-2xl bg-brand-600 px-4 py-2 text-sm whitespace-pre-wrap text-on-brand">{message.text}</p>
      </div>
    );
  }

  const follow = !message.error && !message.streaming ? followUp(message.tools) : undefined;
  return (
    <div className="pmm-in group flex flex-col items-start gap-2">
      {message.text && (
        <div
          className={`max-w-[92%] rounded-2xl px-4 py-2 text-sm leading-relaxed ${
            message.error ? "border border-red-200 bg-red-50 text-red-700" : "border border-slate-200 bg-white text-slate-800"
          }`}
        >
          {message.error ? <p>{message.text}</p> : <Markdown>{message.text}</Markdown>}
        </div>
      )}
      {!message.error &&
        message.cards?.map((card, i) => (
          <div
            key={i}
            data-testid="result-card"
            className="max-w-[92%] rounded-2xl border border-brand-200 bg-brand-50 px-4 py-3 text-sm leading-relaxed text-slate-800"
          >
            <Markdown>{card}</Markdown>
          </div>
        ))}
      {message.question && onChoose && !message.streaming && (
        <div className="ml-1 flex flex-wrap gap-2" role="group" aria-label={`Which ${message.question.query}?`}>
          {message.question.options.map((o) => (
            <button
              key={o.value}
              type="button"
              onClick={() => onChoose(message.question!.id, o.value, o.label)}
              className="rounded-lg border border-brand-300 bg-white px-3 py-2 text-left text-sm text-slate-800 hover:bg-brand-50"
            >
              {o.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => onChoose(message.question!.id, "skip", "Skip")}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-600 hover:bg-slate-100"
          >
            Skip
          </button>
        </div>
      )}
      {message.saved && message.saved.length > 0 && (
        <p className="ml-1 text-xs font-medium text-brand-700" data-testid="saved-state">
          ✓ In your log: {message.saved.join("; ")}
        </p>
      )}
      {message.retry && onRetry && (
        <button
          type="button"
          onClick={() => onRetry(message)}
          className="ml-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-800 hover:bg-slate-100"
        >
          {message.retry.label}
        </button>
      )}
      {chips && chips.length > 0 && !message.error && !message.streaming && (
        <div className="ml-1 flex flex-wrap gap-2" aria-label="Suggested next steps">
          {chips.map((c) => (
            <button
              key={c.label}
              type="button"
              onClick={() => onChip?.(c)}
              className="rounded-full border border-brand-200 bg-white px-3 py-1 text-xs font-medium text-brand-700 hover:bg-brand-50"
            >
              {c.label}
            </button>
          ))}
        </div>
      )}
      <div className="mt-1 ml-1 flex items-center gap-3 text-xs">
        {message.provider && !message.streaming && <span className="text-slate-500">{providerLabel(message.provider)}</span>}
        {onFeedback && !message.error && !message.streaming && message.text && (
          <span className="flex items-center gap-1 text-slate-500">
            {rated ? (
              <span role="status">Thanks for the feedback</span>
            ) : (
              (["up", "down"] as const).map((r) => (
                <button
                  key={r}
                  type="button"
                  aria-label={r === "up" ? "Helpful answer" : "Unhelpful answer"}
                  onClick={() => {
                    setRated(true);
                    onFeedback(r);
                  }}
                  className="rounded px-1 hover:bg-slate-100"
                >
                  {r === "up" ? "👍" : "👎"}
                </button>
              ))
            )}
          </span>
        )}
        {follow && (
          <Link href={follow.href} className="font-medium text-brand-700 hover:underline">
            {follow.text}
          </Link>
        )}
        {!message.error && !message.streaming && message.text && (
          <button
            type="button"
            onClick={() => void copy()}
            className="text-slate-400 opacity-0 transition-opacity group-hover:opacity-100 hover:text-slate-600 focus:opacity-100"
          >
            {copied ? "Copied" : "Copy"}
          </button>
        )}
      </div>
    </div>
  );
}

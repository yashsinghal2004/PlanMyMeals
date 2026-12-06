"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, authRequest } from "@/lib/api";
import { ThemeToggle } from "@/components/layout/theme-toggle";

interface ConversationSummary {
  id: string;
  title: string;
  updated_at: string;
}

const LINKS = [
  { href: "/dashboard", label: "Today", icon: "📊" },
  { href: "/plan", label: "Meal plan", icon: "🥗" },
  { href: "/profile", label: "Profile", icon: "👤" },
  { href: "/privacy", label: "Privacy", icon: "🔒" },
];

export function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname();
  const router = useRouter();
  const active = useSearchParams().get("c");
  const qc = useQueryClient();
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");

  const chats = useQuery({
    queryKey: ["conversations"],
    queryFn: () => api<{ conversations: ConversationSummary[] }>("/conversations"),
  });
  const rename = useMutation({
    mutationFn: (v: { id: string; title: string }) =>
      api(`/conversations/${v.id}`, { method: "PATCH", body: JSON.stringify({ title: v.title }) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["conversations"] }),
  });
  const remove = useMutation({
    mutationFn: (id: string) => api<void>(`/conversations/${id}`, { method: "DELETE" }),
    onSuccess: (_, id) => {
      void qc.invalidateQueries({ queryKey: ["conversations"] });
      if (id === active) router.push("/chat");
    },
  });

  async function logout() {
    await authRequest("logout");
    qc.clear();
    router.replace("/login");
    router.refresh();
  }

  function commitRename(id: string) {
    const title = draft.trim();
    setEditing(null);
    if (title) rename.mutate({ id, title });
  }

  const onChat = pathname === "/chat";

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-slate-200 bg-sidebar" aria-label="Sidebar">
      <div className="flex items-center justify-between px-4 pt-4">
        <Link href="/dashboard" onClick={onNavigate} className="text-lg font-bold text-brand-700">
          PlanMyMeals
        </Link>
      </div>

      <div className="px-3 pt-3">
        <Link
          href="/chat"
          onClick={onNavigate}
          className="flex w-full items-center justify-center rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-on-brand hover:bg-brand-700"
        >
          + New chat
        </Link>
      </div>

      <nav aria-label="Pages" className="px-3 pt-3">
        {LINKS.map((l) => {
          const current = pathname.startsWith(l.href);
          return (
            <Link
              key={l.href}
              href={l.href}
              onClick={onNavigate}
              aria-current={current ? "page" : undefined}
              className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium ${
                current ? "bg-brand-50 text-brand-700" : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <span aria-hidden>{l.icon}</span>
              {l.label}
            </Link>
          );
        })}
      </nav>

      <p className="px-6 pt-4 pb-1 text-xs font-semibold tracking-wide text-slate-400 uppercase">Chats</p>
      <ul className="min-h-0 flex-1 space-y-0.5 overflow-y-auto px-3 pb-2" aria-label="Saved chats">
        {chats.isPending && <li className="px-3 py-2 text-xs text-slate-400">Loading…</li>}
        {chats.data?.conversations.length === 0 && <li className="px-3 py-2 text-xs text-slate-400">No chats yet</li>}
        {chats.data?.conversations.map((c) => {
          const selected = onChat && c.id === active;
          return (
            <li key={c.id} className={`group flex items-center rounded-lg ${selected ? "bg-slate-200" : "hover:bg-slate-100"}`}>
              {editing === c.id ? (
                <input
                  autoFocus
                  value={draft}
                  maxLength={80}
                  aria-label="Chat title"
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={() => commitRename(c.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") commitRename(c.id);
                    if (e.key === "Escape") setEditing(null);
                  }}
                  className="m-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
                />
              ) : (
                <>
                  <Link
                    href={`/chat?c=${encodeURIComponent(c.id)}`}
                    onClick={onNavigate}
                    aria-current={selected ? "page" : undefined}
                    className="min-w-0 flex-1 truncate px-3 py-1.5 text-sm text-slate-700"
                    title={c.title}
                  >
                    {c.title}
                  </Link>
                  <button
                    type="button"
                    aria-label={`Rename ${c.title}`}
                    onClick={() => {
                      setDraft(c.title);
                      setEditing(c.id);
                    }}
                    className="px-1 text-xs text-slate-400 opacity-0 group-hover:opacity-100 hover:text-slate-700 focus:opacity-100"
                  >
                    ✎
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${c.title}`}
                    onClick={() => {
                      if (window.confirm("Delete this chat?")) remove.mutate(c.id);
                    }}
                    className="px-2 text-xs text-slate-400 opacity-0 group-hover:opacity-100 hover:text-red-600 focus:opacity-100"
                  >
                    ✕
                  </button>
                </>
              )}
            </li>
          );
        })}
      </ul>

      <div className="space-y-2 border-t border-slate-200 p-3">
        <ThemeToggle />
        <button
          type="button"
          onClick={() => void logout()}
          className="w-full rounded-lg px-3 py-1.5 text-left text-sm text-slate-600 hover:bg-slate-100"
        >
          Log out
        </button>
      </div>
    </aside>
  );
}

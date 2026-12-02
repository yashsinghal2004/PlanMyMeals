"use client";

import { useRouter } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, authRequest } from "@/lib/api";
import type { MemorySnapshot } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";

export default function PrivacyPage() {
  const qc = useQueryClient();
  const router = useRouter();
  const memory = useQuery({ queryKey: ["memory"], queryFn: () => api<MemorySnapshot>("/memory") });

  const forget = useMutation({
    mutationFn: (kind?: "condition" | "dislike") => api(`/memory${kind ? `?kind=${kind}` : ""}`, { method: "DELETE" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["memory"] }),
  });

  const deleteAccount = useMutation({
    mutationFn: async () => {
      await api("/me", { method: "DELETE" });
      await authRequest("logout");
    },
    onSuccess: () => {
      qc.clear();
      router.replace("/");
    },
  });

  function confirmDelete() {
    if (window.confirm("Delete your account and all your data permanently? This cannot be undone.")) {
      deleteAccount.mutate();
    }
  }

  const rows: { kind: "condition" | "dislike"; title: string; items: string[] }[] = [
    { kind: "condition", title: "Health notes I remember", items: memory.data?.conditions ?? [] },
    { kind: "dislike", title: "Foods you dislike", items: memory.data?.dislikes ?? [] },
  ];

  return (
    <div className="max-w-2xl space-y-5">
      <Card>
        <CardTitle>What I remember about you</CardTitle>
        <p className="mb-4 text-sm text-slate-600">
          Only what you told me. You can clear any of it at any time, and it stays private to your account.
        </p>
        {memory.isPending ? (
          <p className="text-sm text-slate-500">Loading…</p>
        ) : (
          <div className="space-y-4">
            {rows.map((r) => (
              <div key={r.kind} className="flex items-start justify-between gap-4">
                <div>
                  <h3 className="text-sm font-medium">{r.title}</h3>
                  <p className="text-sm text-slate-600">{r.items.length ? r.items.join(", ") : "Nothing saved."}</p>
                </div>
                <Button variant="secondary" disabled={!r.items.length || forget.isPending} onClick={() => forget.mutate(r.kind)}>
                  Forget
                </Button>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card>
        <CardTitle>Delete account</CardTitle>
        <p className="mb-4 text-sm text-slate-600">
          Permanently removes your profile, meal logs, plans, conversation history and everything above.
        </p>
        <Button variant="danger" onClick={confirmDelete} disabled={deleteAccount.isPending}>
          {deleteAccount.isPending ? "Deleting…" : "Delete my account"}
        </Button>
      </Card>
    </div>
  );
}

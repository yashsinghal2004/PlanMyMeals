"use client";

import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { label } from "@/lib/format";
import type { DaySummary, HistoryDay } from "@/lib/types";
import { Card, CardTitle } from "@/components/ui/card";
import { MacroBar } from "@/components/dashboard/macro-bar";
import { CalorieRing } from "@/components/dashboard/calorie-ring";
import { HistoryChart } from "@/components/dashboard/history-chart";

export default function DashboardPage() {
  const qc = useQueryClient();
  const today = useQuery({ queryKey: ["meals", "today"], queryFn: () => api<DaySummary>("/meals") });
  const history = useQuery({
    queryKey: ["history"],
    queryFn: () => api<{ days: HistoryDay[] }>("/history?days=7"),
  });
  const remove = useMutation({
    mutationFn: (id: number) => api<void>(`/meals/${id}`, { method: "DELETE" }),
    onSuccess: () => qc.invalidateQueries(),
  });

  if (today.isPending)
    return (
      <div className="grid gap-5 md:grid-cols-2" aria-busy="true" aria-label="Loading your day">
        {[0, 1, 2].map((i) => (
          <div key={i} className={`h-56 animate-pulse rounded-2xl bg-slate-200 ${i === 2 ? "md:col-span-2" : ""}`} />
        ))}
      </div>
    );
  if (today.isError) return <p role="alert" className="text-red-600">Couldn&apos;t load your day. Please refresh.</p>;

  const day = today.data;
  const t = day.targets;

  return (
    <div className="grid gap-5 md:grid-cols-2">
      <Card className="pmm-in">
        <CardTitle>Today</CardTitle>
        {t ? (
          <div className="space-y-4">
            <CalorieRing eaten={day.totals.calories} target={t.calories} />
            <MacroBar name="Protein" value={day.totals.protein_g} target={t.protein_g} unit="g" />
            <MacroBar name="Carbs" value={day.totals.carbs_g} target={t.carbs_g} unit="g" />
            <MacroBar name="Fat" value={day.totals.fat_g} target={t.fat_g} unit="g" />
          </div>
        ) : (
          <p className="text-sm text-slate-600">
            Add your details in the{" "}
            <Link href="/chat" className="font-medium text-brand-700 underline">
              assistant
            </Link>{" "}
            or your{" "}
            <Link href="/profile" className="font-medium text-brand-700 underline">
              profile
            </Link>{" "}
            to see your daily targets.
          </p>
        )}
      </Card>

      <Card>
        <CardTitle>Last 7 days</CardTitle>
        {history.data ? (
          <HistoryChart days={history.data.days} target={t?.calories ?? null} />
        ) : (
          <p className="text-sm text-slate-500">Loading…</p>
        )}
      </Card>

      <Card className="md:col-span-2">
        <CardTitle>Logged today</CardTitle>
        {day.entries.length === 0 ? (
          <div className="py-4 text-center">
            <p className="text-sm text-slate-600">Nothing logged yet today.</p>
            <Link
              href="/chat"
              className="mt-3 inline-block rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-on-brand hover:bg-brand-700"
            >
              Log a meal in chat →
            </Link>
          </div>
        ) : (
          <ul className="divide-y divide-slate-100">
            {day.entries.map((e) => (
              <li key={e.id} className="flex items-center justify-between py-2 text-sm">
                <span>
                  <span className="font-medium">
                    {e.servings} × {e.food_name}
                  </span>{" "}
                  <span className="text-slate-500">· {label(e.meal_type)}</span>
                </span>
                <span className="flex items-center gap-3">
                  <span className="text-slate-600">{Math.round(e.macros.calories)} kcal</span>
                  <button
                    onClick={() => remove.mutate(e.id)}
                    disabled={remove.isPending}
                    aria-label={`Remove ${e.food_name}`}
                    className="text-slate-400 hover:text-red-600"
                  >
                    ✕
                  </button>
                </span>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}

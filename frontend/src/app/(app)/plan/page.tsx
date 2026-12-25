"use client";

import { useState } from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import { label } from "@/lib/format";
import type { MealPlan, PlanResponse } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { MacroBar } from "@/components/dashboard/macro-bar";
import { SampleDataNote } from "@/components/ui/sample-data-note";

const MEAL_ICON: Record<string, string> = { breakfast: "🌅", lunch: "☀️", dinner: "🌙", snack: "🍎" };
const DAY_OPTIONS = [1, 3, 5, 7];

function PlanDay({ plan, title }: { plan: MealPlan; title?: string }) {
  const t = plan.targets;
  return (
    <section className="pmm-in space-y-4" aria-label={title ?? "Meal plan"}>
      {title && <h2 className="text-lg font-semibold">{title}</h2>}
      <Card>
        <CardTitle>Day total vs. your target</CardTitle>
        <div className="grid gap-3 sm:grid-cols-2">
          <MacroBar name="Calories" value={plan.totals.calories} target={t.calories} unit="kcal" />
          <MacroBar name="Protein" value={plan.totals.protein_g} target={t.protein_g} unit="g" />
          <MacroBar name="Carbs" value={plan.totals.carbs_g} target={t.carbs_g} unit="g" />
          <MacroBar name="Fat" value={plan.totals.fat_g} target={t.fat_g} unit="g" />
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Filtered by your diet and listed allergens · within {Math.abs(plan.calorie_error_pct).toFixed(1)}% of your calorie target
        </p>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        {plan.meals.map((m) => (
          <Card key={m.meal_type}>
            <div className="mb-2 flex items-baseline justify-between">
              <h3 className="font-semibold">
                <span aria-hidden>{MEAL_ICON[m.meal_type] ?? "🍽️"} </span>
                {label(m.meal_type)}
              </h3>
              <span className="text-sm font-medium text-brand-700">{Math.round(m.totals.calories)} kcal</span>
            </div>
            <ul className="divide-y divide-slate-100 text-sm">
              {m.items.map((i) => (
                <li key={i.food_id} className="flex justify-between gap-3 py-2">
                  <span>
                    <span className="font-medium">{i.name}</span>
                    <span className="block text-xs text-slate-500">
                      {i.servings} × {i.serving} · P {Math.round(i.macros.protein_g)}g · C {Math.round(i.macros.carbs_g)}g · F{" "}
                      {Math.round(i.macros.fat_g)}g
                    </span>
                  </span>
                  <span className="whitespace-nowrap text-slate-600">{Math.round(i.macros.calories)} kcal</span>
                </li>
              ))}
            </ul>
          </Card>
        ))}
      </div>
    </section>
  );
}

export default function PlanPage() {
  const qc = useQueryClient();
  const [days, setDays] = useState(1);
  const latest = useQuery({
    queryKey: ["plan", "latest"],
    queryFn: async () => {
      try {
        return await api<PlanResponse>("/meal-plan/latest");
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
  });
  const generate = useMutation({
    mutationFn: () => api<PlanResponse>(`/meal-plan?days=${days}`, { method: "POST" }),
    onSuccess: (data) => qc.setQueryData(["plan", "latest"], data),
  });

  const plans = latest.data?.plans ?? [];
  const notes = Array.from(new Set([...(generate.data?.notes ?? []), ...plans.flatMap((p) => p.notes)]));
  const err = generate.error;
  const missing = err instanceof ApiError && err.status === 409 ? err.message : undefined;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Your meal plan</h1>
          <p className="text-sm text-slate-600">Plans are filtered by your diet and listed allergens, with a calorie floor.</p>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-sm text-slate-600" htmlFor="days">
            Days
          </label>
          <select
            id="days"
            value={days}
            onChange={(e) => setDays(Number(e.target.value))}
            className="rounded-lg border border-slate-300 bg-white px-2 py-2 text-sm"
          >
            {DAY_OPTIONS.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
          <Button onClick={() => generate.mutate()} disabled={generate.isPending}>
            {generate.isPending ? "Planning…" : plans.length ? "Regenerate" : "Generate plan"}
          </Button>
        </div>
      </div>

      <SampleDataNote />

      {err && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
          {missing ? (
            <>
              {missing}. Tell the{" "}
              <Link href="/chat" className="font-medium underline">
                assistant
              </Link>{" "}
              or fill in your{" "}
              <Link href="/profile" className="font-medium underline">
                profile
              </Link>
              .
            </>
          ) : (
            err.message
          )}
        </p>
      )}

      {latest.isPending ? (
        <div className="space-y-3" aria-busy="true">
          <div className="h-32 animate-pulse rounded-2xl bg-slate-200" />
          <div className="h-40 animate-pulse rounded-2xl bg-slate-200" />
        </div>
      ) : plans.length === 0 ? (
        <Card className="py-10 text-center">
          <p className="text-4xl" aria-hidden>
            🥗
          </p>
          <p className="mt-2 font-semibold">No plan yet</p>
          <p className="mx-auto mt-1 max-w-sm text-sm text-slate-600">
            Pick how many days and generate one. Once your profile is set, it takes a second.
          </p>
        </Card>
      ) : (
        <div className="space-y-8">
          {plans.map((p, idx) => (
            <PlanDay key={idx} plan={p} title={plans.length > 1 ? `Day ${idx + 1}` : undefined} />
          ))}
        </div>
      )}

      {notes.length > 0 && (
        <ul className="space-y-1 rounded-2xl border border-slate-200 bg-white p-4 text-xs text-slate-500">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

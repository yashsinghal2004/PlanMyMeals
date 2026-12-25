"use client";

import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import { label } from "@/lib/format";
import { newActionId } from "@/lib/ids";
import type { DaySummary, Food, MealType } from "@/lib/types";
import { Card, CardTitle } from "@/components/ui/card";

interface LogAction {
  food: Food;
  body: string;
  key: string;
}

const MEALS: MealType[] = ["breakfast", "lunch", "dinner", "snack"];

/** Sensible default for the current time, so most logs need no meal-type tap. */
export function defaultMeal(hour = new Date().getHours()): MealType {
  if (hour < 11) return "breakfast";
  if (hour < 16) return "lunch";
  if (hour < 18) return "snack";
  return "dinner";
}

/** Log food in two taps: pick it from "your usual" or search, tap once. Undo is one tap away. */
export function QuickLog() {
  const qc = useQueryClient();
  const [query, setQuery] = useState("");
  const [term, setTerm] = useState("");
  // Safe to read the clock here: this renders only after the Today data has loaded in the browser.
  const [meal, setMeal] = useState<MealType>(() => defaultMeal());
  const [servings, setServings] = useState(1);
  const [last, setLast] = useState<{ id: number; name: string } | null>(null);

  useEffect(() => {
    const t = setTimeout(() => setTerm(query.trim()), 200); // wait for a pause in typing
    return () => clearTimeout(t);
  }, [query]);

  const recents = useQuery({ queryKey: ["foods", "recent"], queryFn: () => api<Food[]>("/foods/recent?limit=8") });
  const results = useQuery({
    queryKey: ["foods", "search", term],
    queryFn: () => api<Food[]>(`/foods/search?q=${encodeURIComponent(term)}&limit=6`),
    enabled: term.length >= 2,
  });

  const log = useMutation({
    // `body` and `key` are fixed at the tap, so "Retry" repeats exactly that action and cannot log it twice.
    mutationFn: ({ food, body, key }: LogAction) =>
      api<DaySummary>("/meals", { method: "POST", headers: { "Idempotency-Key": key }, body }).then((day) => ({ food, day })),
    onSuccess: ({ food, day }) => {
      const entry = [...day.entries].reverse().find((e) => e.food_id === food.id);
      setLast(entry ? { id: entry.id, name: food.name } : null);
      setQuery("");
      void qc.invalidateQueries();
    },
  });
  const undo = useMutation({
    mutationFn: (id: number) => api<void>(`/meals/${id}`, { method: "DELETE" }),
    onSuccess: () => {
      setLast(null);
      void qc.invalidateQueries();
    },
  });

  const searching = term.length >= 2;
  const foods = searching ? (results.data ?? []) : (recents.data ?? []);
  const heading = searching ? "Results" : "Your usual";

  return (
    <Card>
      <CardTitle>Log food</CardTitle>
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search a food, e.g. roti, paneer, banana"
          aria-label="Search foods"
          className="min-w-0 flex-1 rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-base text-slate-900 sm:text-sm"
        />
        <label className="flex items-center gap-1 text-xs text-slate-500">
          Servings
          <select
            value={servings}
            onChange={(e) => setServings(Number(e.target.value))}
            aria-label="Servings"
            className="rounded-lg border border-slate-300 bg-white px-2 py-2 text-sm text-slate-900"
          >
            {[0.5, 1, 1.5, 2, 3, 4].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="mt-3 flex flex-wrap gap-1.5" role="group" aria-label="Meal">
        {MEALS.map((m) => (
          <button
            key={m}
            type="button"
            aria-pressed={meal === m}
            onClick={() => setMeal(m)}
            className={`rounded-full border px-3 py-1 text-xs font-medium ${
              meal === m ? "border-brand-600 bg-brand-600 text-on-brand" : "border-slate-200 text-slate-600 hover:bg-slate-100"
            }`}
          >
            {label(m)}
          </button>
        ))}
      </div>

      {foods.length > 0 && (
        <>
          <p className="mt-4 mb-1 text-xs font-semibold tracking-wide text-slate-400 uppercase">{heading}</p>
          <ul className="grid gap-1.5 sm:grid-cols-2">
            {foods.map((f) => (
              <li key={f.id}>
                <button
                  type="button"
                  disabled={log.isPending}
                  onClick={() =>
                    log.mutate({
                      food: f,
                      key: newActionId(),
                      body: JSON.stringify({ food_id: f.id, servings, meal_type: meal }),
                    })
                  }
                  aria-label={`Log ${f.name}`}
                  className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 px-3 py-2 text-left text-sm hover:border-brand-300 hover:bg-brand-50 disabled:opacity-60"
                >
                  <span className="min-w-0">
                    <span className="block truncate font-medium text-slate-800">{f.name}</span>
                    <span className="block truncate text-xs text-slate-500">{f.serving}</span>
                  </span>
                  <span className="shrink-0 text-xs text-slate-500">{Math.round(f.macros.calories * servings)} kcal</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
      {searching && !results.isFetching && foods.length === 0 && (
        <p className="mt-3 text-sm text-slate-500">
          No match for &ldquo;{term}&rdquo;. Try another word, or describe it to the assistant.
        </p>
      )}
      {!searching && !recents.isPending && foods.length === 0 && (
        <p className="mt-3 text-xs text-slate-500">Foods you log often will show up here for one-tap logging.</p>
      )}

      <div aria-live="polite" className="mt-3 min-h-5 text-sm">
        {log.isError && (
          <span role="alert" className="text-red-600">
            {log.error instanceof ApiError ? log.error.message : "Couldn't confirm that was saved."}{" "}
            <button type="button" onClick={() => log.variables && log.mutate(log.variables)} className="font-medium underline">
              Retry
            </button>
          </span>
        )}
        {last && !log.isError && (
          <span className="text-slate-700">
            Logged <strong>{last.name}</strong>.{" "}
            <button type="button" onClick={() => undo.mutate(last.id)} className="font-medium text-brand-700 underline">
              Undo
            </button>
          </span>
        )}
      </div>
    </Card>
  );
}

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QuickLog, defaultMeal } from "@/components/dashboard/quick-log";
import { nextStep } from "@/components/dashboard/next-step";
import type { DaySummary, Food, Profile } from "@/lib/types";

afterEach(() => vi.restoreAllMocks());

const macros = { calories: 100, protein_g: 4, carbs_g: 20, fat_g: 1 };
const food = (id: string, name: string): Food => ({
  id,
  name,
  serving: "1 piece",
  category: "grain",
  diet: "vegan",
  allergens: [],
  macros,
});
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function renderLog() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <QuickLog />
    </QueryClientProvider>,
  );
}

describe("QuickLog", () => {
  it("logs a frequent food in one tap, then offers undo", async () => {
    const day = { entries: [{ id: 7, food_id: "f1", food_name: "Roti", servings: 1, meal_type: "lunch", macros }] };
    const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      const path = String(url);
      if (path.includes("/foods/recent")) return json([food("f1", "Roti")]);
      if (path.endsWith("/meals") && init?.method === "POST") return json(day, 201);
      if (path.endsWith("/meals/7") && init?.method === "DELETE") return new Response(null, { status: 204 });
      return json([]);
    });
    renderLog();
    fireEvent.click(await screen.findByRole("button", { name: "Log Roti" }));
    expect(await screen.findByText(/Logged/)).toBeInTheDocument();
    const post = spy.mock.calls.find(([, i]) => i?.method === "POST");
    expect(JSON.parse(String(post?.[1]?.body))).toMatchObject({ food_id: "f1", servings: 1 });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(screen.queryByText(/Logged/)).not.toBeInTheDocument());
    expect(spy.mock.calls.some(([u, i]) => String(u).endsWith("/meals/7") && i?.method === "DELETE")).toBe(true);
  });

  it("searches after a pause in typing", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url) =>
      String(url).includes("/foods/search") ? json([food("f2", "Paneer tikka")]) : json([]),
    );
    renderLog();
    fireEvent.change(screen.getByLabelText("Search foods"), { target: { value: "pan" } });
    expect(await screen.findByRole("button", { name: "Log Paneer tikka" })).toBeInTheDocument();
    expect(spy.mock.calls.some(([u]) => String(u).includes("/foods/search?q=pan"))).toBe(true);
  });

  it("picks a meal by time of day", () => {
    expect(defaultMeal(8)).toBe("breakfast");
    expect(defaultMeal(13)).toBe("lunch");
    expect(defaultMeal(17)).toBe("snack");
    expect(defaultMeal(20)).toBe("dinner");
  });
});

describe("nextStep", () => {
  const profile = { age: 28, sex: "male", weight_kg: 80, height_cm: 178, activity_level: "moderate", goal_type: "lose" } as Profile;
  const day = (eaten: number, entries = 1): DaySummary =>
    ({
      entries: Array.from({ length: entries }, (_, i) => ({ id: i })),
      totals: { ...macros, calories: eaten },
      targets: { ...macros, calories: 2000, bmr: 1, tdee: 1, adjustments: [] },
    }) as unknown as DaySummary;

  it("asks for the profile first, then a first log, then suggests what fits", () => {
    expect(nextStep({ ...profile, age: null }, day(0, 0)).href).toBe("/profile");
    expect(nextStep(profile, day(0, 0)).title).toMatch(/first meal/i);
    expect(nextStep(profile, day(1200)).title).toBe("800 kcal left today");
    expect(nextStep(profile, day(1990)).title).toBe("You're right on target");
    expect(nextStep(profile, day(2400)).title).toBe("A little over today");
  });
});

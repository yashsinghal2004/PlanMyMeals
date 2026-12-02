import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import PlanPage from "@/app/(app)/plan/page";

afterEach(() => vi.restoreAllMocks());

const macros = { calories: 500, protein_g: 30, carbs_g: 60, fat_g: 15 };
const plan = {
  targets: { bmr: 1700, tdee: 2400, calories: 2000, protein_g: 120, carbs_g: 250, fat_g: 60, adjustments: [] },
  meals: [{ meal_type: "breakfast", items: [{ food_id: "oats", name: "Oats", serving: "1 bowl", servings: 1, macros }], totals: macros }],
  totals: macros,
  calorie_error_pct: 0.8,
  source: "algorithm",
  notes: ["Not medical advice."],
};

function renderPage() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <PlanPage />
    </QueryClientProvider>,
  );
}

describe("PlanPage", () => {
  it("shows the empty state when no plan exists, then renders a generated plan", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      if (String(url).includes("/meal-plan/latest")) return new Response(JSON.stringify({ detail: "none" }), { status: 404 });
      expect(init?.method).toBe("POST");
      return new Response(JSON.stringify({ plan, plans: [plan], notes: [] }), { status: 200 });
    });
    renderPage();
    expect(await screen.findByText("No plan yet")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Generate plan" }));
    expect(await screen.findByText("Oats")).toBeInTheDocument();
    expect(screen.getByText("Not medical advice.")).toBeInTheDocument();
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/meal-plan?days=1"))).toBe(true);
  });

  it("points to the profile when details are missing", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url) =>
      String(url).includes("/latest")
        ? new Response("{}", { status: 404 })
        : new Response(JSON.stringify({ detail: { missing: ["age", "weight_kg"] } }), { status: 409 }),
    );
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Generate plan" }));
    expect(await screen.findByText(/Still needed: age, weight_kg/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "profile" })).toBeInTheDocument();
  });
});

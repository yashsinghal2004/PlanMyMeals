export type Sex = "male" | "female";
export type ActivityLevel = "sedentary" | "light" | "moderate" | "very_active" | "extra_active";
export type GoalType = "lose" | "maintain" | "gain";
export type Diet = "omnivore" | "vegetarian" | "vegan";

export interface Profile {
  age: number | null;
  sex: Sex | null;
  weight_kg: number | null;
  height_cm: number | null;
  activity_level: ActivityLevel | null;
  goal_type: GoalType | null;
  goal_weight_kg: number | null;
  diet: Diet;
  allergies: string[];
}

export interface Macros {
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
}

export interface Targets extends Macros {
  bmr: number;
  tdee: number;
  adjustments: string[];
}

export interface LogEntry {
  id: number;
  meal_type: string;
  food_id: string;
  food_name: string;
  servings: number;
  macros: Macros;
}

export interface DaySummary {
  date: string;
  entries: LogEntry[];
  totals: Macros;
  by_meal: Record<string, Macros>;
  targets: Targets | null;
  remaining: Macros | null;
}

export interface HistoryDay {
  date: string;
  totals: Macros;
}

export interface ChatReply {
  reply: string;
  intent: string;
  data: Record<string, unknown> | null;
}

export interface MemorySnapshot {
  conditions: string[];
  dislikes: string[];
}

export interface PlanItem {
  food_id: string;
  name: string;
  serving: string;
  servings: number;
  macros: Macros;
}

export interface PlanMeal {
  meal_type: string;
  items: PlanItem[];
  totals: Macros;
}

export interface MealPlan {
  targets: Targets;
  meals: PlanMeal[];
  totals: Macros;
  calorie_error_pct: number;
  source: string;
  notes: string[];
}

export interface PlanResponse {
  plan: MealPlan;
  plans: MealPlan[];
  notes?: string[];
}

export interface Food {
  id: string;
  name: string;
  serving: string;
  category: string;
  diet: Diet;
  allergens: string[];
  /** "unknown" means an empty `allergens` list says nothing about safety. */
  allergen_status?: "declared" | "unknown";
  verification?: "sample" | "verified";
  source?: string;
  macros: Macros;
}

export type MealType = "breakfast" | "lunch" | "dinner" | "snack";

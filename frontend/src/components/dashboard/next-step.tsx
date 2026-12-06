import Link from "next/link";
import type { DaySummary, Profile } from "@/lib/types";

export interface NextStep {
  title: string;
  body: string;
  href: string;
  cta: string;
}

/** The single most useful thing to do now, decided from the user's state (pure, so it is easy to test). */
export function nextStep(profile: Profile | undefined, day: DaySummary): NextStep {
  const missing = profile
    ? (["age", "sex", "weight_kg", "height_cm", "activity_level", "goal_type"] as const).filter((k) => profile[k] == null)
    : [];
  if (!day.targets || missing.length > 0) {
    return {
      title: "Set up your targets",
      body: missing.length
        ? `${missing.length} detail${missing.length === 1 ? "" : "s"} left. Then you'll see how many calories and how much protein you need.`
        : "Add your details to get daily calorie and protein targets.",
      href: "/profile",
      cta: "Finish profile",
    };
  }
  if (day.entries.length === 0) {
    return {
      title: "Log your first meal today",
      body: "Search below, or tell the assistant what you ate.",
      href: "/chat?ask=What%20should%20I%20eat%20next%3F",
      cta: "Get an idea",
    };
  }
  const left = Math.round(day.targets.calories - day.totals.calories);
  if (left > 150) {
    return {
      title: `${left} kcal left today`,
      body: "Want something that fits what's left?",
      href: "/chat?ask=What%20should%20I%20eat%20next%3F",
      cta: "Suggest a meal",
    };
  }
  return {
    title: left >= -150 ? "You're right on target" : "A little over today",
    body: "Plan tomorrow so it's easy to stay on track.",
    href: "/plan",
    cta: "Plan meals",
  };
}

export function NextStepCard({ step }: { step: NextStep }) {
  return (
    <div className="pmm-in flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-brand-200 bg-brand-50 p-4 md:col-span-2">
      <div>
        <p className="text-sm font-semibold text-slate-900">{step.title}</p>
        <p className="text-sm text-slate-600">{step.body}</p>
      </div>
      <Link
        href={step.href}
        className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-on-brand hover:bg-brand-700"
      >
        {step.cta}
      </Link>
    </div>
  );
}

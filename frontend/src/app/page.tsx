import Link from "next/link";

const FEATURES = [
  ["Filtered meal plans", "Foods with your listed allergens are left out by code. The food data is an unverified sample, so check ingredients yourself."],
  ["Log in plain English", '"I had 2 rotis and dal for lunch" is all it takes. Calories and macros are computed for you.'],
  ["Remembers you", "Your goals, dislikes and health notes are remembered, visible, and erasable any time."],
  ["Safety first", "Extreme diets and medical situations get a careful answer, not a risky calorie plan."],
];

const STEPS = [
  ["1", "Tell it about you", "Age, weight, goal, diet, allergies. In a sentence, no forms."],
  ["2", "Get a meal plan", "Targets are calculated by code, never guessed by an AI."],
  ["3", "Log meals by chatting", "Ambiguous foods get a question, not a wrong guess."],
];

function ChatPreview() {
  return (
    <div
      className="w-full max-w-sm rounded-2xl border border-slate-200 bg-white p-4 text-sm shadow-lg"
      role="img"
      aria-label="Example conversation: the user logs two rotis and chicken, the assistant asks which chicken dish, then shows remaining calories"
    >
      <p className="ml-auto w-fit max-w-[85%] rounded-2xl bg-brand-600 px-3 py-2 text-on-brand">I had 2 rotis and chicken for lunch</p>
      <p className="mt-2 w-fit max-w-[90%] rounded-2xl bg-slate-100 px-3 py-2 text-slate-800">
        By “chicken” did you mean: 1. Chicken Biryani · 2. Grilled Chicken Breast · 3. Chicken Sandwich?
      </p>
      <p className="mt-2 ml-auto w-fit rounded-2xl bg-brand-600 px-3 py-2 text-on-brand">2</p>
      <p className="mt-2 w-fit max-w-[90%] rounded-2xl bg-slate-100 px-3 py-2 text-slate-800">
        Logged ✓ Today: 475 / 2255 kcal · <span className="font-medium text-brand-700">1780 left</span>
      </p>
    </div>
  );
}

export default function Home() {
  return (
    <main id="main" className="mx-auto min-h-dvh max-w-5xl px-6 py-12 sm:py-20">
      <header className="flex items-center justify-between">
        <p className="text-sm font-semibold tracking-widest text-brand-700 uppercase">PlanMyMeals</p>
        <Link href="/login" className="text-sm font-medium text-slate-600 hover:text-slate-900">
          Log in
        </Link>
      </header>

      <section className="mt-12 grid items-center gap-12 lg:grid-cols-2">
        <div>
          <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">Eat well without the guesswork.</h1>
          <p className="mt-4 max-w-xl text-lg text-slate-600">
            An AI nutrition assistant that computes your targets, builds meal plans around your diet, and tracks your day from a
            single chat.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link href="/register" className="rounded-lg bg-brand-600 px-5 py-2.5 font-medium text-on-brand hover:bg-brand-700">
              Get started free
            </Link>
            <Link href="/login" className="rounded-lg border border-slate-300 bg-white px-5 py-2.5 font-medium hover:bg-slate-50">
              Log in
            </Link>
          </div>
          <p className="mt-3 text-xs text-slate-500">No credit card. Delete your account and all data anytime.</p>
        </div>
        <ChatPreview />
      </section>

      <section aria-labelledby="how" className="mt-20">
        <h2 id="how" className="text-2xl font-bold">
          How it works
        </h2>
        <ol className="mt-5 grid gap-4 sm:grid-cols-3">
          {STEPS.map(([n, title, body]) => (
            <li key={n} className="rounded-2xl border border-slate-200 bg-white p-5">
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-brand-600 text-sm font-bold text-on-brand">{n}</span>
              <h3 className="mt-3 font-semibold">{title}</h3>
              <p className="mt-1 text-sm text-slate-600">{body}</p>
            </li>
          ))}
        </ol>
      </section>

      <ul className="mt-12 grid gap-4 sm:grid-cols-2">
        {FEATURES.map(([title, body]) => (
          <li key={title} className="rounded-2xl border border-slate-200 bg-white p-5">
            <h2 className="font-semibold">{title}</h2>
            <p className="mt-1 text-sm text-slate-600">{body}</p>
          </li>
        ))}
      </ul>

      <footer className="mt-16 border-t border-slate-200 pt-6 text-xs text-slate-500">
        General nutrition information, not medical advice. Talk to a doctor or dietitian about health conditions.
      </footer>
    </main>
  );
}

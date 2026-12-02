"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { authRequest } from "@/lib/api";

const LINKS = [
  { href: "/chat", label: "Assistant", icon: "💬" },
  { href: "/plan", label: "Meal plan", icon: "🥗" },
  { href: "/dashboard", label: "Today", icon: "📊" },
  { href: "/profile", label: "Profile", icon: "👤" },
  { href: "/privacy", label: "Privacy", icon: "🔒" },
];

export function AppNav() {
  const pathname = usePathname();
  const router = useRouter();

  async function logout() {
    await authRequest("logout");
    router.replace("/login");
    router.refresh();
  }

  return (
    <>
      <header className="border-b border-slate-200 bg-white">
        <nav aria-label="Main" className="mx-auto flex max-w-5xl items-center gap-1 px-4 py-3">
          <Link href="/chat" className="mr-4 text-lg font-bold text-brand-700">
            PlanMyMeals
          </Link>
          <div className="hidden items-center gap-1 md:flex">
            {LINKS.map((l) => {
              const active = pathname.startsWith(l.href);
              return (
                <Link
                  key={l.href}
                  href={l.href}
                  aria-current={active ? "page" : undefined}
                  className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                    active ? "bg-brand-50 text-brand-700" : "text-slate-600 hover:bg-slate-100"
                  }`}
                >
                  {l.label}
                </Link>
              );
            })}
          </div>
          <button onClick={logout} className="ml-auto rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100">
            Log out
          </button>
        </nav>
      </header>

      {/* Thumb-reach navigation on phones */}
      <nav
        aria-label="Primary"
        className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-5 border-t border-slate-200 bg-white pb-[env(safe-area-inset-bottom)] md:hidden"
      >
        {LINKS.map((l) => {
          const active = pathname.startsWith(l.href);
          return (
            <Link
              key={l.href}
              href={l.href}
              aria-current={active ? "page" : undefined}
              className={`flex flex-col items-center gap-0.5 py-2 text-[11px] font-medium ${
                active ? "text-brand-700" : "text-slate-500"
              }`}
            >
              <span aria-hidden className="text-lg leading-none">
                {l.icon}
              </span>
              {l.label}
            </Link>
          );
        })}
      </nav>
    </>
  );
}

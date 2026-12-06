"use client";

import { Suspense, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { Sidebar } from "@/components/layout/sidebar";

/** Left sidebar (a slide-out drawer on small screens) beside the page. Chat fills the height; other pages scroll. */
export function AppShell({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const fullHeight = usePathname() === "/chat";

  return (
    <div className="flex h-dvh overflow-hidden">
      <div className="hidden md:block">
        <Suspense fallback={<div className="h-full w-72 border-r border-slate-200 bg-sidebar" />}>
          <Sidebar />
        </Suspense>
      </div>

      {open && (
        <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true" aria-label="Menu">
          <button
            type="button"
            aria-label="Close menu"
            onClick={() => setOpen(false)}
            className="absolute inset-0 bg-black/40"
          />
          <div className="relative h-full w-72 max-w-[85vw]">
            <Suspense fallback={null}>
              <Sidebar onNavigate={() => setOpen(false)} />
            </Suspense>
          </div>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-slate-200 px-4 py-2 md:hidden">
          <button
            type="button"
            aria-label="Open menu"
            aria-expanded={open}
            onClick={() => setOpen(true)}
            className="rounded-lg px-2 py-1 text-lg text-slate-600 hover:bg-slate-100"
          >
            ☰
          </button>
          <span className="font-bold text-brand-700">PlanMyMeals</span>
        </header>
        <main id="main" className={fullHeight ? "min-h-0 flex-1" : "flex-1 overflow-y-auto"}>
          {fullHeight ? children : <div className="mx-auto max-w-5xl px-4 py-6">{children}</div>}
        </main>
      </div>
    </div>
  );
}

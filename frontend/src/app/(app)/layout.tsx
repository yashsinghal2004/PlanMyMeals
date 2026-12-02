import type { ReactNode } from "react";
import { AppNav } from "@/components/layout/app-nav";

export default function AppLayout({ children }: { children: ReactNode }) {
  return (
    <>
      <AppNav />
      <main id="main" className="mx-auto max-w-5xl px-4 py-6 pb-24 md:pb-6">
        {children}
      </main>
    </>
  );
}

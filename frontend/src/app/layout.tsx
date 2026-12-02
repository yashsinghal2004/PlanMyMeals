import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Providers } from "@/components/providers";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "PlanMyMeals", template: "%s · PlanMyMeals" },
  description: "AI nutrition assistant with verified, allergy-safe meal plans and effortless food tracking.",
  openGraph: {
    title: "PlanMyMeals",
    description: "Verified, allergy-safe meal plans and food tracking from a single chat.",
    type: "website",
  },
  appleWebApp: { capable: true, title: "PlanMyMeals", statusBarStyle: "default" },
};

export const viewport: Viewport = { themeColor: [{ media: "(prefers-color-scheme: dark)", color: "#0b1120" }, { media: "(prefers-color-scheme: light)", color: "#059669" }], width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-2 focus:rounded-lg focus:bg-white focus:px-3 focus:py-2">
          Skip to content
        </a>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}

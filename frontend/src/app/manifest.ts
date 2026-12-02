import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "PlanMyMeals",
    short_name: "PlanMyMeals",
    description: "Verified, allergy-safe meal plans and effortless food tracking.",
    start_url: "/chat",
    display: "standalone",
    background_color: "#f8fafc",
    theme_color: "#059669",
    icons: [{ src: "/icon.svg", sizes: "any", type: "image/svg+xml", purpose: "any" }],
  };
}

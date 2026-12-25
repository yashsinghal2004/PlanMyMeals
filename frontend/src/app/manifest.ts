import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "PlanMyMeals",
    short_name: "PlanMyMeals",
    description: "Meal plans and food tracking by chat. Sample data, not medical advice.",
    start_url: "/chat",
    display: "standalone",
    background_color: "#f8fafc",
    theme_color: "#059669",
    icons: [{ src: "/icon.svg", sizes: "any", type: "image/svg+xml", purpose: "any" }],
  };
}

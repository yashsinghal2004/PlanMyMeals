import { defineConfig, devices } from "@playwright/test";

/** Browser tests of the meal-logging journey against a real API and a production build (run `npm run e2e`). */
const python = process.env.E2E_PYTHON ?? "python";
const channel = process.env.E2E_BROWSER_CHANNEL; // e.g. "chrome" to use an installed browser

const api = (mode: string, port: number) => ({
  command: `"${python}" e2e/serve-api.py ${mode} ${port}`,
  url: `http://127.0.0.1:${port}/health`,
  reuseExistingServer: false,
});
const web = (port: number, apiPort: number) => ({
  command: `npx next start -p ${port}`,
  url: `http://localhost:${port}/login`,
  env: { BACKEND_URL: `http://127.0.0.1:${apiPort}` },
  reuseExistingServer: false,
});

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  timeout: 90_000,
  expect: { timeout: 30_000 },
  forbidOnly: !!process.env.CI,
  reporter: [["list"], ["./e2e/run-record.ts"]],
  use: { baseURL: "http://localhost:3765", trace: "retain-on-failure" },
  projects: [
    { name: "desktop", use: { viewport: { width: 1280, height: 800 }, channel } },
    { name: "mobile", use: { ...devices["Pixel 7"], channel } },
  ],
  webServer: [api("offline", 8765), api("outage", 8766), web(3765, 8765), web(3766, 8766)],
});

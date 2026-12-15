import { defineConfig, devices } from "@playwright/test";

/** Captures docs/screenshots from a RUNNING deployment: `E2E_BASE_URL=http://localhost:8080 npm run screenshots`. */
export default defineConfig({
  testDir: "./e2e",
  testMatch: /screenshots\.spec\.ts/,
  timeout: 15 * 60_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:8080",
    ...devices["Desktop Chrome"],
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
    actionTimeout: 30_000,
  },
});

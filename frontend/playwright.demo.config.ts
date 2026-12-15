import { defineConfig, devices } from "@playwright/test";

/** Records docs/demo from a RUNNING deployment: `E2E_BASE_URL=http://localhost:8080 npm run demo`. */
export default defineConfig({
  testDir: "./e2e",
  testMatch: /demo\.spec\.ts/,
  timeout: 10 * 60_000,
  workers: 1,
  reporter: [["list"]],
  outputDir: "./test-results/demo",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:8080",
    ...devices["Desktop Chrome"],
    viewport: { width: 1280, height: 720 },
    video: { mode: "on", size: { width: 1280, height: 720 } },
    launchOptions: { slowMo: 350 },
    actionTimeout: 30_000,
  },
});

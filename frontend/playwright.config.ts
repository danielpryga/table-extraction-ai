import { defineConfig, devices } from "@playwright/test";

/**
 * E2E tests run the real stack and the real models (no mocks), so the first run downloads the
 * Table Transformer weights. Set E2E_BASE_URL to test an already running deployment (for example
 * `docker compose up`); otherwise the API (thread executor, SQLite) and the Vite dev server are
 * started here. E2E_PYTHON selects the interpreter used for the API (default: python).
 */
const external = process.env.E2E_BASE_URL;
const python = process.env.E2E_PYTHON ?? "python";

export default defineConfig({
  testDir: "./e2e",
  testIgnore: /(screenshots|demo)\.spec\.ts/,
  timeout: 5 * 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: external ?? "http://localhost:5173",
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
  },
  webServer: external
    ? undefined
    : [
        {
          command: `${python} -m uvicorn app.main:app --port 8000`,
          cwd: "../backend",
          url: "http://localhost:8000/api/v1/health",
          reuseExistingServer: !process.env.CI,
          timeout: 120_000,
          env: {
            PYTHONPATH: "..",
            TEA_JOB_EXECUTION: "thread",
            TEA_DATABASE_URL: "sqlite:///./data/e2e.db",
            TEA_STORAGE_DIR: "./data/e2e-storage",
            TEA_RATE_LIMIT_DEFAULT: "5000/minute",
            TEA_RATE_LIMIT_UPLOAD: "500/minute",
            TEA_LOG_JSON: "false",
          },
        },
        {
          command: "npm run dev -- --port 5173 --strictPort",
          url: "http://localhost:5173",
          reuseExistingServer: !process.env.CI,
          timeout: 60_000,
        },
      ],
});

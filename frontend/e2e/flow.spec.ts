import path from "node:path";
import { expect, test } from "@playwright/test";

const EXAMPLE = path.resolve(import.meta.dirname, "../../examples/01_bordered_simple.pdf");

test("upload, extract, correct, persist and preview an export", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();

  await page
    .getByRole("navigation", { name: "Primary" })
    .getByRole("link", { name: /upload/i })
    .click();
  await page.locator('input[type="file"]').setInputFiles(EXAMPLE);
  await page.getByRole("button", { name: /Process 1 file/ }).click();

  // Real pipeline: model download + inference can take a while on a cold CPU.
  await page.getByRole("button", { name: "Open" }).click({ timeout: 4 * 60_000 });
  await expect(page.getByRole("region", { name: "Extracted table" })).toBeVisible();

  const grid = page.getByTestId("editor-table");
  await expect(grid).toBeVisible({ timeout: 30_000 });
  const rows = await grid.getByRole("row").count();
  expect(rows).toBeGreaterThan(3);

  // Edit a body cell, save, reload: the correction must persist.
  const cell = grid.locator("tbody td").nth(1);
  await cell.dblclick();
  const input = page.getByLabel(/Edit cell row/);
  await input.fill("E2E-EDIT");
  await input.press("Enter");
  await page.getByRole("button", { name: /Save changes/ }).click();
  await expect(page.getByText("Changes saved.")).toBeVisible();
  await page.reload();
  await expect(page.getByTestId("editor-table")).toContainText("E2E-EDIT");

  // Export preview contains the corrected value.
  await page.getByLabel("Export format").selectOption("csv");
  await page.getByRole("button", { name: /Preview/ }).click();
  await expect(page.getByTestId("export-preview")).toContainText("E2E-EDIT");

  // The download itself works.
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /^Export$/ }).click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/\.csv$/);
});

test("history lists processed documents and filters by status", async ({ page }) => {
  await page.goto("/history");
  await expect(page.getByRole("heading", { name: "Processing history" })).toBeVisible();
  await page.getByLabel("Filter by status").selectOption("failed");
  // Filter is applied server-side; either rows or the empty state, never a crash.
  await expect(page.getByTestId("error-state")).toHaveCount(0);
});

test("rejects an unsupported file before upload", async ({ page }) => {
  await page.goto("/upload");
  await page
    .locator('input[type="file"]')
    .setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
  await expect(page.getByText(/Unsupported type/)).toBeVisible();
  await expect(page.getByRole("button", { name: /Process/ })).toBeDisabled();
});

test("the viewer shows a clear error for an unknown document", async ({ page }) => {
  await page.goto("/documents/00000000-0000-0000-0000-000000000000");
  await expect(page.getByTestId("error-state")).toBeVisible();
});

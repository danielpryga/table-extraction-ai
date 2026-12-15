/**
 * Records the screen capture behind docs/demo/demo.gif: upload, processing, detection, structure,
 * inspection, manual edit, Excel export. A real browser against the real stack; nothing is mocked.
 * `scripts/make_demo_gif.sh` converts the recorded video to a GIF.
 */
import path from "node:path";
import { expect, test } from "@playwright/test";

const EXAMPLE = path.resolve(import.meta.dirname, "../../examples/04_multilevel_header.pdf");

test("demo: upload to Excel export", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
  await page.waitForTimeout(1200);

  await page
    .getByRole("navigation", { name: "Primary" })
    .getByRole("link", { name: /upload/i })
    .click();
  await page.locator('input[type="file"]').setInputFiles(EXAMPLE);
  await page.waitForTimeout(800);
  await page.getByRole("button", { name: /Process 1 file/ }).click();

  // processing (real models; progress is visible on the page until "Open" appears)
  await page.getByRole("button", { name: "Open" }).click({ timeout: 4 * 60_000 });
  await expect(page.getByRole("region", { name: "Extracted table" })).toBeVisible();
  const overlay = page.locator("svg[aria-label='Detected structure overlay']");
  await expect(overlay).toBeVisible({ timeout: 60_000 });
  await page.waitForTimeout(2500); // detection and structure overlay

  const grid = page.getByTestId("editor-table");
  await expect(grid).toBeVisible();
  await grid.locator("tbody td").nth(2).hover(); // inspect: cell highlights on the page
  await page.waitForTimeout(1500);

  // manual edit
  await grid.locator("tbody td").nth(1).dblclick();
  const input = page.getByLabel(/Edit cell row/);
  await input.fill("Corrected by hand");
  await input.press("Enter");
  await page.getByRole("button", { name: /Save changes/ }).click();
  await expect(page.getByText("Changes saved.")).toBeVisible();
  await page.waitForTimeout(1200);

  // Excel export
  await page.getByLabel("Export format").selectOption("xlsx");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /^Export$/ }).click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/\.xlsx$/);
  await page.waitForTimeout(2000);
});

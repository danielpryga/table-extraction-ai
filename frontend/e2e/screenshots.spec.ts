/**
 * Generates docs/screenshots/*.png from a running deployment, using the real pipeline on the synthetic
 * documents in examples/. Nothing here is mocked or composited.
 *
 *   docker compose up -d --build
 *   cd frontend && E2E_BASE_URL=http://localhost:8080 npm run screenshots
 */
import fs from "node:fs";
import path from "node:path";
import { type APIRequestContext, type Page, expect, test } from "@playwright/test";

const ROOT = path.resolve(import.meta.dirname, "../..");
const OUT = path.join(ROOT, "docs", "screenshots");
const ex = (name: string) => path.join(ROOT, "examples", name);

type Doc = { id: string; jobId: string };

async function seed(api: APIRequestContext, file: string, options: object): Promise<Doc> {
  const res = await api.post("/api/v1/documents", {
    multipart: {
      file: {
        name: path.basename(file),
        mimeType: "application/pdf",
        buffer: fs.readFileSync(file),
      },
      options: JSON.stringify(options),
    },
  });
  expect(res.ok(), await res.text()).toBeTruthy();
  const body = await res.json();
  return { id: body.document.id, jobId: body.job.id };
}

async function finish(api: APIRequestContext, d: Doc) {
  await expect
    .poll(async () => (await (await api.get(`/api/v1/jobs/${d.jobId}`)).json()).status, {
      timeout: 8 * 60_000,
      intervals: [2000],
    })
    .toMatch(/succeeded|failed/);
  const job = await (await api.get(`/api/v1/jobs/${d.jobId}`)).json();
  expect(job.status, job.error ?? "").toBe("succeeded");
}

const shot = (page: Page, name: string) =>
  page.screenshot({ path: path.join(OUT, name), animations: "disabled" });

async function openViewer(page: Page, id: string) {
  await page.goto(`/documents/${id}`);
  await expect(page.getByTestId("editor-table")).toBeVisible({ timeout: 60_000 });
  await expect(page.locator("svg[aria-label='Detected structure overlay']")).toBeVisible();
}

test("capture all screenshots", async ({ page, request }) => {
  fs.mkdirSync(OUT, { recursive: true });
  const native = await seed(request, ex("01_bordered_simple.pdf"), {
    ocr_engine: "native",
    languages: ["en"],
  });
  const merged = await seed(request, ex("04_multilevel_header.pdf"), {
    ocr_engine: "native",
    languages: ["en"],
  });
  const polish = await seed(request, ex("06_polish_diacritics.pdf"), {
    ocr_engine: "native",
    languages: ["pl", "en"],
  });
  const lowq = await seed(request, ex("09_low_quality_scan.pdf"), {
    ocr_engine: "tesseract",
    languages: ["en"],
    deskew: true,
  });
  for (const d of [native, merged, polish, lowq]) await finish(request, d);

  // 01 dashboard
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
  await expect(page.getByText("No documents processed yet")).toHaveCount(0);
  await page.waitForTimeout(800);
  await shot(page, "01-dashboard.png");

  // 02 upload: files queued, not yet submitted
  await page.goto("/upload");
  await page
    .locator('input[type="file"]')
    .setInputFiles([ex("02_borderless_financial.pdf"), ex("07_two_tables.pdf")]);
  await expect(page.getByText("02_borderless_financial.pdf")).toBeVisible();
  await shot(page, "02-document-upload.png");

  // 03 processing: submit a scan and capture while the job is running
  await page
    .locator('input[type="file"]')
    .setInputFiles([])
    .catch(() => undefined);
  await page.goto("/upload");
  await page.locator('input[type="file"]').setInputFiles(ex("08_scanned_rotated.pdf"));
  await page.getByLabel("OCR engine").selectOption("tesseract");
  await page.getByRole("button", { name: /Process 1 file/ }).click();
  await expect(page.getByRole("progressbar").first()).toBeVisible({ timeout: 30_000 });
  await shot(page, "03-document-processing.png");

  // 04 detection: only table boxes
  await openViewer(page, native.id);
  await page.getByText("Cells", { exact: true }).click();
  await page.getByText("Confidence", { exact: true }).click();
  await shot(page, "04-table-detection.png");

  // 05 structure: cells layer, merged-header document
  await openViewer(page, merged.id);
  await page.getByText("Confidence", { exact: true }).click();
  await shot(page, "05-structure-recognition.png");

  // 06 editor: a cell in edit mode
  await openViewer(page, native.id);
  await page.getByTestId("editor-table").locator("tbody td").nth(2).dblclick();
  await expect(page.getByLabel(/Edit cell row/)).toBeVisible();
  await shot(page, "06-table-editor.png");
  await page.keyboard.press("Escape");

  // 07 OCR confidence: noisy scan with flagged cells and OCR words
  await openViewer(page, lowq.id);
  await page.getByText("OCR words", { exact: true }).click();
  const review = page.getByRole("button", { name: /Review \(/ });
  if (await review.count()) await review.click();
  await shot(page, "07-ocr-confidence.png");

  // 08 / 09 model laboratory
  await page.goto("/lab");
  await expect(page.getByText("microsoft/table-transformer-detection").first()).toBeVisible();
  await shot(page, "08-model-laboratory.png");
  await page.getByRole("tab", { name: "Benchmarks" }).click();
  await expect(page.getByTestId("provenance")).toBeVisible();
  await page.waitForTimeout(1200); // chart animations
  await shot(page, "09-benchmark-results.png");

  // 10 export preview (Markdown of the Polish document)
  await openViewer(page, polish.id);
  await page.getByLabel("Export format").selectOption("md");
  await page.getByRole("button", { name: /Preview/ }).click();
  await expect(page.getByTestId("export-preview")).toBeVisible();
  await shot(page, "10-export-preview.png");

  // 11 history
  await page.goto("/history");
  await expect(page.getByText("01_bordered_simple.pdf").first()).toBeVisible();
  await shot(page, "11-processing-history.png");

  // 12 dark mode
  await openViewer(page, native.id);
  await page.getByRole("button", { name: "Switch to dark theme" }).first().click();
  await page.waitForTimeout(400);
  await shot(page, "12-dark-mode.png");
  await page.getByRole("button", { name: "Switch to light theme" }).first().click();

  // 13 mobile
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/documents/${native.id}`);
  await expect(page.getByTestId("editor-table")).toBeVisible({ timeout: 30_000 });
  await shot(page, "13-mobile-view.png");
});

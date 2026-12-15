import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import Lab from "@/pages/Lab";
import { renderWithProviders } from "./render";
import { server } from "./server";

// Shape mirrors ml/evaluation/runner.py output. Values are arbitrary test data, not measurements.
const lat = { n: 3, median_s: 0.5, p95_s: 0.9 };
const det = (p: number) => ({ precision: p, recall: p, f1: p, tp: 1, fp: 0, fn: 0, mean_iou: 0.9 });
const run = {
  id: "synthetic-benchmark",
  name: "synthetic",
  created: "2025-02-01T10:00:00+00:00",
  quick: false,
  environment: { cpu_count: 8, ram_gb: 32, device: "cpu", torch: "2.x" },
  dataset: {
    generator: "ml.datasets.synthetic",
    seed_ranges: { train: [1, 2], val: [3, 4], test: [5, 6] },
    split_level: "document",
  },
  notes: "Synthetic data only.",
  experiments: {
    detection: {
      n_documents: 3,
      methods: {
        classical_opencv: {
          ...det(0.5),
          ap50: 0.4,
          map_50_95: 0.3,
          latency: lat,
          score_histogram: { edges: [0, 0.5, 1], counts: [1, 2] },
          by_border_style: { full: det(0.5) },
        },
        table_transformer: {
          ...det(0.9),
          ap50: 0.9,
          map_50_95: 0.8,
          latency: lat,
          score_histogram: { edges: [0, 0.5, 1], counts: [0, 3] },
          by_border_style: { full: det(0.9), none: det(0.8) },
        },
      },
    },
    structure: {
      n_documents: 2,
      latency: lat,
      overall: { teds: 0.9, grits_top: 0.9, grits_con: 0.85, exact: 0.5, shape_ok: 0.75 },
      by_border_style: {
        full: { teds: 0.95, grits_top: 0.9, grits_con: 0.9, cell_acc: 0.9 },
        horizontal: {},
        none: { teds: 0.6, grits_top: 0.7, grits_con: 0.6, cell_acc: 0.5 },
      },
      by_merged_cells: {
        with_spans: { n: 1, teds: 0.7, exact: 0 },
        without_spans: { n: 1, teds: 0.99, exact: 1 },
      },
      per_document: [
        {
          seed: 5,
          border: "none",
          merged: true,
          teds: 0.6,
          grits_top: 0.7,
          cell_acc: 0.5,
          shape_ok: false,
          header_rows_ok: false,
        },
        {
          seed: 6,
          border: "full",
          merged: false,
          teds: 0.99,
          grits_top: 1,
          cell_acc: 1,
          shape_ok: true,
          header_rows_ok: true,
        },
      ],
    },
    ocr: {
      n_documents: 2,
      conditions: "scanned test",
      engines: {
        paddleocr: {
          status: "ok",
          cer: 0.02,
          wer: 0.05,
          cell_exact_match: 0.9,
          mean_confidence_correct: 0.97,
          mean_confidence_incorrect: 0.8,
          latency_per_document: lat,
        },
        tesseract: { status: "unavailable", reason: "tesseract binary not found" },
      },
    },
    preprocessing: {
      variants: {
        none: { cell_exact_match: 0.5, table_shape_correct: 0.5 },
        deskew: { cell_exact_match: 0.9, table_shape_correct: 1 },
      },
    },
  },
};

const models = [
  {
    id: "microsoft/table-transformer-detection",
    task: "detection",
    family: "DETR",
    license: "MIT",
    description: "Detects tables",
    params_m: 28.8,
  },
];

function serve(runs: unknown[], training: unknown[] = []) {
  server.use(
    http.get("/api/v1/benchmarks", () => HttpResponse.json(runs)),
    http.get("/api/v1/models", () => HttpResponse.json(models)),
    http.get("/api/v1/training/runs", () => HttpResponse.json(training)),
  );
}

describe("Model lab", () => {
  it("lists models with licence", async () => {
    serve([run]);
    renderWithProviders(<Lab />);
    expect(await screen.findByText("microsoft/table-transformer-detection")).toBeInTheDocument();
    expect(screen.getByText("MIT")).toBeInTheDocument();
  });

  it("shows provenance and measured benchmark tables", async () => {
    serve([run]);
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: "Benchmarks" }));
    const prov = await screen.findByTestId("provenance");
    expect(prov).toHaveTextContent(/synthetic/i);
    expect(prov).toHaveTextContent("8");
    expect(screen.getByText("table transformer")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /precision, recall and f1/i })).toBeInTheDocument();
  });

  it("labels unavailable OCR engines instead of inventing numbers", async () => {
    serve([run]);
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: /OCR/ }));
    const row = (await screen.findByText("tesseract")).closest("tr")!;
    expect(within(row).getByText("unavailable")).toBeInTheDocument();
    expect(within(row).getByText(/binary not found/)).toBeInTheDocument();
  });

  it("lists the lowest-scoring documents in error analysis", async () => {
    serve([run]);
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: "Error analysis" }));
    const rows = await screen.findAllByRole("row");
    expect(rows[1]).toHaveTextContent("5"); // worst TEDS first
  });

  it("flags quick runs as not representative", async () => {
    serve([{ ...run, quick: true }]);
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: "Benchmarks" }));
    expect(await screen.findByText(/quick run/)).toBeInTheDocument();
  });

  it("shows empty states when nothing was measured or trained", async () => {
    serve([]);
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: "Benchmarks" }));
    expect(await screen.findByText("No benchmark results found")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Training" }));
    expect(await screen.findByText("No training runs recorded")).toBeInTheDocument();
  });

  it("charts real training runs", async () => {
    serve(
      [run],
      [
        {
          id: "run1",
          task: "structure",
          metrics: [
            { epoch: 1, train_loss: 1, val_loss: 1.2 },
            { epoch: 2, train_loss: 0.8, val_loss: 1 },
          ],
        },
      ],
    );
    const user = userEvent.setup();
    renderWithProviders(<Lab />);
    await user.click(await screen.findByRole("tab", { name: "Training" }));
    expect(await screen.findByRole("img", { name: /loss for run1/i })).toBeInTheDocument();
  });
});

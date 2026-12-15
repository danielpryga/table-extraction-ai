import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { describe, expect, it, vi } from "vitest";
import { ApiError, api } from "@/lib/api";
import Dashboard from "@/pages/Dashboard";
import History from "@/pages/History";
import { MAX_MB, validateFile } from "@/lib/files";
import UploadPage from "@/pages/Upload";
import Viewer from "@/pages/Viewer";
import type { Overview } from "@/lib/types";
import { docDetail, job, summary, table } from "./fixtures";
import { renderWithProviders } from "./render";
import { server } from "./server";

const overview = (o: Partial<Overview> = {}): Overview => ({
  documents: 3,
  tables: 4,
  jobs_by_status: { succeeded: 3, failed: 1 },
  success_rate: 0.75,
  avg_processing_s: 4.2,
  avg_ocr_confidence: 0.93,
  tables_needing_review: 1,
  cells_needing_review: 5,
  history: [{ date: "2025-01-01", total: 4, succeeded: 3, failed: 1 }],
  document_kinds: { native_pdf: 2, scanned_pdf: 1 },
  model_stats: [{ model: "tatr-v1.1", jobs: 4, avg_duration_s: 4.2 }],
  ...o,
});

describe("validateFile", () => {
  const f = (name: string, size = 10, type = "") =>
    new File([new Uint8Array(size)], name, { type });
  it("accepts supported types", () => {
    expect(validateFile(f("a.pdf", 10, "application/pdf"))).toBeNull();
    expect(validateFile(f("scan.TIFF"))).toBeNull();
  });
  it("rejects bad type, empty and oversized files", () => {
    expect(validateFile(f("a.exe"))).toMatch(/Unsupported/);
    expect(validateFile(new File([], "a.pdf", { type: "application/pdf" }))).toMatch(/empty/);
    const big = {
      name: "b.pdf",
      type: "application/pdf",
      size: (MAX_MB + 1) * 1024 * 1024,
    } as File;
    expect(validateFile(big)).toMatch(/Larger/);
  });
});

describe("Dashboard", () => {
  it("shows an empty state for a fresh install", async () => {
    server.use(
      http.get("/api/v1/stats/overview", () =>
        HttpResponse.json(overview({ documents: 0, tables: 0 })),
      ),
      http.get("/api/v1/jobs", () => HttpResponse.json({ items: [], total: 0 })),
    );
    renderWithProviders(<Dashboard />);
    expect(await screen.findByText("No documents processed yet")).toBeInTheDocument();
  });

  it("renders measured stats and recent jobs", async () => {
    server.use(
      http.get("/api/v1/stats/overview", () => HttpResponse.json(overview())),
      http.get("/api/v1/jobs", () => HttpResponse.json({ items: [job()], total: 1 })),
    );
    renderWithProviders(<Dashboard />);
    expect(await screen.findByText("75%")).toBeInTheDocument();
    expect(await screen.findByText("invoice.pdf")).toBeInTheDocument();
  });

  it("shows a retryable error", async () => {
    server.use(
      http.get("/api/v1/stats/overview", () =>
        HttpResponse.json({ error: { code: "internal", message: "db down" } }, { status: 500 }),
      ),
    );
    renderWithProviders(<Dashboard />);
    expect(await screen.findByText(/db down/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /try again/i })).toBeInTheDocument();
  });
});

describe("Upload", () => {
  // jsdom's File/Blob cannot be serialised by Node's fetch (a known jsdom/undici gap),
  // so the multipart call is stubbed here; the real endpoint is covered by backend and e2e tests.
  it("rejects an unsupported file client-side and uploads a valid one", async () => {
    const upload = vi
      .spyOn(api, "upload")
      .mockResolvedValue({ document: docDetail(), job: job({ status: "queued", progress: 0 }) });
    server.use(http.get("/api/v1/jobs/j1", () => HttpResponse.json(job())));
    const user = userEvent.setup({ applyAccept: false });
    const { container } = renderWithProviders(<UploadPage />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    await user.upload(input, [
      new File(["x"], "evil.exe"),
      new File(["%PDF-1.4"], "ok.pdf", { type: "application/pdf" }),
    ]);
    expect(await screen.findByText(/Unsupported type/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Process 1 file/ }));
    await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));
    expect(upload.mock.calls[0][0].name).toBe("ok.pdf");
    expect(await screen.findByRole("button", { name: "Open" })).toBeInTheDocument();
    upload.mockRestore();
  });

  it("shows the server's rejection message", async () => {
    const upload = vi
      .spyOn(api, "upload")
      .mockRejectedValue(new ApiError(422, "invalid_file", "File content is not a PDF"));
    const user = userEvent.setup();
    const { container } = renderWithProviders(<UploadPage />);
    await user.upload(
      container.querySelector('input[type="file"]') as HTMLInputElement,
      new File(["x"], "fake.pdf", { type: "application/pdf" }),
    );
    await user.click(screen.getByRole("button", { name: /Process/ }));
    expect(await screen.findByText(/not a PDF/)).toBeInTheDocument();
    upload.mockRestore();
  });

  it("starts empty", () => {
    renderWithProviders(<UploadPage />);
    expect(screen.getByText("No files selected")).toBeInTheDocument();
  });
});

describe("History", () => {
  it("lists jobs, filters by status and sorts server-side", async () => {
    const urls: string[] = [];
    server.use(
      http.get("/api/v1/jobs", ({ request }) => {
        urls.push(request.url);
        return HttpResponse.json({
          items: [
            job(),
            job({
              id: "j2",
              status: "failed",
              filename: "bad.pdf",
              error: "Corrupt PDF",
              error_code: "invalid_file",
            }),
          ],
          total: 2,
        });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(<History />);
    expect(await screen.findByText("bad.pdf")).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Filter by status"), "failed");
    await waitFor(() => expect(urls.some((u) => u.includes("status=failed"))).toBe(true));
    await user.type(screen.getByLabelText("Search documents"), "bad");
    await waitFor(() => expect(urls.some((u) => u.includes("q=bad"))).toBe(true));
  });

  it("reprocesses a job", async () => {
    let called = false;
    server.use(
      http.get("/api/v1/jobs", () => HttpResponse.json({ items: [job()], total: 1 })),
      http.post("/api/v1/jobs/j1/reprocess", () => {
        called = true;
        return HttpResponse.json(job({ id: "j9", status: "queued" }), { status: 202 });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(<History />);
    await screen.findByText("invoice.pdf");
    await user.click(screen.getByRole("button", { name: /reprocess/i }));
    await waitFor(() => expect(called).toBe(true));
  });

  it("shows an empty state", async () => {
    server.use(http.get("/api/v1/jobs", () => HttpResponse.json({ items: [], total: 0 })));
    renderWithProviders(<History />);
    expect(await screen.findByText("No processing history yet")).toBeInTheDocument();
  });
});

describe("Viewer", () => {
  const route = { route: "/documents/d1", path: "/documents/:docId" };
  const handlers = (d = docDetail()) => [
    http.get("/api/v1/documents/d1", () => HttpResponse.json(d)),
    http.get("/api/v1/documents/d1/tables", () => HttpResponse.json([summary(table())])),
    http.get("/api/v1/tables/t1", () => HttpResponse.json(table())),
    http.get("/api/v1/documents/d1/pages/0/words", () => HttpResponse.json([])),
  ];

  it("shows the page and the editable table side by side", async () => {
    server.use(...handlers());
    renderWithProviders(<Viewer />, route);
    expect(await screen.findByText("Bolt")).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Original document" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Extracted table" })).toBeInTheDocument();
    expect(screen.getByText(/Page 1 \/ 1/)).toBeInTheDocument();
  });

  it("downloads an export of the chosen format", async () => {
    let body: unknown;
    server.use(
      ...handlers(),
      http.post("/api/v1/documents/d1/exports", async ({ request }) => {
        body = await request.json();
        return new HttpResponse("a,b", {
          headers: { "Content-Disposition": "attachment; filename*=UTF-8''invoice.csv" },
        });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(<Viewer />, route);
    await screen.findByText("Bolt");
    await user.selectOptions(screen.getByLabelText("Export format"), "csv");
    await user.click(screen.getByRole("button", { name: /Export/ }));
    await waitFor(() => expect(body).toMatchObject({ format: "csv", table_ids: ["t1"] }));
  });

  it("reports an export failure", async () => {
    server.use(
      ...handlers(),
      http.post("/api/v1/documents/d1/exports", () =>
        HttpResponse.json({ error: { code: "bad", message: "Cannot export" } }, { status: 400 }),
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(<Viewer />, route);
    await screen.findByText("Bolt");
    await user.click(screen.getByRole("button", { name: /Export/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot export");
  });

  it("shows progress while a job is running", async () => {
    server.use(
      ...handlers(
        docDetail({
          jobs: [job({ status: "running", progress: 0.4, message: "Detecting tables" })],
        }),
      ),
    );
    renderWithProviders(<Viewer />, route);
    expect(await screen.findByText(/Processing… 40%/)).toBeInTheDocument();
  });

  it("explains a failed job", async () => {
    server.use(
      ...handlers(
        docDetail({
          jobs: [job({ status: "failed", error: "Corrupt PDF", error_code: "invalid_file" })],
        }),
      ),
    );
    renderWithProviders(<Viewer />, route);
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText(/Corrupt PDF/)).toBeInTheDocument();
  });

  it("handles a missing document", async () => {
    server.use(
      http.get("/api/v1/documents/d1", () =>
        HttpResponse.json(
          { error: { code: "not_found", message: "Document not found" } },
          { status: 404 },
        ),
      ),
    );
    renderWithProviders(<Viewer />, route);
    expect(await screen.findByText(/Document not found/)).toBeInTheDocument();
  });

  it("says when a page has no tables", async () => {
    server.use(
      ...handlers(),
      http.get("/api/v1/documents/d1/tables", () => HttpResponse.json([])),
    );
    renderWithProviders(<Viewer />, route);
    expect(await screen.findByText("No tables detected on this page")).toBeInTheDocument();
  });
});

describe("Viewer export preview", () => {
  const route = { route: "/documents/d1", path: "/documents/:docId" };
  const base = () => [
    http.get("/api/v1/documents/d1", () => HttpResponse.json(docDetail())),
    http.get("/api/v1/documents/d1/tables", () => HttpResponse.json([summary(table())])),
    http.get("/api/v1/tables/t1", () => HttpResponse.json(table())),
    http.get("/api/v1/documents/d1/pages/0/words", () => HttpResponse.json([])),
  ];

  it("previews text formats without downloading", async () => {
    server.use(
      ...base(),
      http.post(
        "/api/v1/documents/d1/exports",
        () =>
          new HttpResponse("Item,Price\nBolt,1.20", {
            headers: { "Content-Disposition": "attachment; filename*=UTF-8''invoice.csv" },
          }),
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(<Viewer />, route);
    await screen.findByText("Bolt");
    await user.selectOptions(screen.getByLabelText("Export format"), "csv");
    await user.click(screen.getByRole("button", { name: /Preview/ }));
    const panel = await screen.findByTestId("export-preview");
    expect(panel).toHaveTextContent("Item,Price");
    expect(panel).toHaveTextContent("invoice.csv");
    await user.click(within(panel).getByRole("button", { name: "Close" }));
    expect(screen.queryByTestId("export-preview")).toBeNull();
  });

  it("explains that binary formats cannot be previewed as text", async () => {
    server.use(
      ...base(),
      http.post(
        "/api/v1/documents/d1/exports",
        () =>
          new HttpResponse(new Uint8Array([80, 75, 3, 4]), {
            headers: { "Content-Disposition": "attachment; filename*=UTF-8''invoice.xlsx" },
          }),
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(<Viewer />, route);
    await screen.findByText("Bolt");
    await user.click(screen.getByRole("button", { name: /Preview/ }));
    expect(await screen.findByText(/Binary format/)).toBeInTheDocument();
  });
});

import type { Cell, DocumentDetail, Job, Table, TableSummary } from "@/lib/types";

export const cell = (o: Partial<Cell> & Pick<Cell, "id" | "row" | "col">): Cell => ({
  row_span: 1,
  col_span: 1,
  bbox: [o.col * 100, o.row * 30, o.col * 100 + 100, o.row * 30 + 30],
  text: `r${o.row}c${o.col}`,
  original_text: `r${o.row}c${o.col}`,
  confidence: 0.98,
  is_header: o.row === 0,
  is_row_header: false,
  data_type: "text",
  needs_review: false,
  review_reasons: [],
  ...o,
});

/** 3 rows x 2 cols; one low-confidence cell. */
export const table = (): Table => ({
  id: "t1",
  job_id: "j1",
  document_id: "d1",
  page_index: 0,
  bbox: [0, 0, 200, 90],
  detection_score: 0.99,
  structure_score: 0.95,
  n_rows: 3,
  n_cols: 2,
  header_rows: 1,
  column_types: ["text", "decimal"],
  warnings: [],
  corrected: false,
  version: 1,
  review_count: 1,
  cells: [
    cell({ id: "c00", row: 0, col: 0, text: "Item", original_text: "Item" }),
    cell({ id: "c01", row: 0, col: 1, text: "Price", original_text: "Price" }),
    cell({ id: "c10", row: 1, col: 0, text: "Bolt", original_text: "Bolt" }),
    cell({
      id: "c11",
      row: 1,
      col: 1,
      text: "1.20",
      original_text: "1.20",
      confidence: 0.4,
      needs_review: true,
      review_reasons: ["low_confidence"],
      data_type: "decimal",
    }),
    cell({ id: "c20", row: 2, col: 0, text: "Nut", original_text: "Nut" }),
    cell({ id: "c21", row: 2, col: 1, text: "0.35", original_text: "0.35", data_type: "decimal" }),
  ],
});

export const summary = (t: Table): TableSummary => {
  const { cells: _cells, ...rest } = t;
  void _cells;
  return rest;
};

export const job = (o: Partial<Job> = {}): Job => ({
  id: "j1",
  document_id: "d1",
  status: "succeeded",
  progress: 1,
  message: null,
  error: null,
  error_code: null,
  attempts: 1,
  model_version: "tatr-v1.1",
  reprocess_of: null,
  created_at: "2025-01-01T10:00:00Z",
  started_at: "2025-01-01T10:00:01Z",
  finished_at: "2025-01-01T10:00:05Z",
  duration_s: 4,
  config: { languages: ["en"] },
  filename: "invoice.pdf",
  n_tables: 1,
  ...o,
});

export const docDetail = (o: Partial<DocumentDetail> = {}): DocumentDetail => ({
  id: "d1",
  filename: "invoice.pdf",
  mime: "application/pdf",
  size_bytes: 12345,
  kind: "native_pdf",
  n_pages: 1,
  created_at: "2025-01-01T10:00:00Z",
  pages: [
    {
      page_index: 0,
      width: 600,
      height: 800,
      dpi: 150,
      has_text_layer: true,
      ocr_engine: "native",
      geometry: {},
    },
  ],
  jobs: [job()],
  ...o,
});

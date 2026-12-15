export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type BBox = [number, number, number, number];

export interface ProcessingOptions {
  ocr_engine: "auto" | "native" | "tesseract" | "paddleocr";
  languages: ("en" | "pl")[];
  detector: "tatr" | "classical";
  pages: string | null;
  dpi: number;
  detection_threshold: number;
  structure_threshold: number;
  min_confidence: number;
  deskew: boolean;
  detect_orientation: boolean;
  perspective: boolean;
  denoise: "none" | "median" | "nlm";
  contrast: boolean;
  adaptive_threshold: boolean;
  morphology: "none" | "open" | "close";
}

export interface DocumentOut {
  id: string;
  filename: string;
  mime: string;
  size_bytes: number;
  kind: string | null;
  n_pages: number | null;
  created_at: string;
}

export interface Job {
  id: string;
  document_id: string;
  status: JobStatus;
  progress: number;
  message: string | null;
  error: string | null;
  error_code: string | null;
  attempts: number;
  model_version: string | null;
  reprocess_of: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  duration_s: number | null;
  config: Partial<ProcessingOptions>;
  filename: string | null;
  n_tables: number | null;
}

export interface PageInfo {
  page_index: number;
  width: number;
  height: number;
  dpi: number;
  has_text_layer: boolean;
  ocr_engine: string | null;
  geometry: Record<string, unknown>;
}

export interface DocumentDetail extends DocumentOut {
  pages: PageInfo[];
  jobs: Job[];
}

export interface Word {
  text: string;
  bbox: BBox;
  confidence: number;
  source: string;
}

export interface Cell {
  id: string;
  row: number;
  col: number;
  row_span: number;
  col_span: number;
  bbox: BBox;
  text: string;
  original_text: string;
  confidence: number;
  is_header: boolean;
  is_row_header: boolean;
  data_type: string;
  needs_review: boolean;
  review_reasons: string[];
}

export interface TableSummary {
  id: string;
  job_id: string;
  document_id: string;
  page_index: number;
  bbox: BBox;
  detection_score: number;
  structure_score: number;
  n_rows: number;
  n_cols: number;
  header_rows: number;
  column_types: string[];
  warnings: string[];
  corrected: boolean;
  version: number;
  review_count: number;
}
export interface Table extends TableSummary {
  cells: Cell[];
}

export interface Overview {
  documents: number;
  tables: number;
  jobs_by_status: Record<string, number>;
  success_rate: number | null;
  avg_processing_s: number | null;
  avg_ocr_confidence: number | null;
  tables_needing_review: number;
  cells_needing_review: number;
  history: { date: string; total: number; succeeded: number; failed: number }[];
  document_kinds: Record<string, number>;
  model_stats: { model: string; jobs: number; avg_duration_s: number | null }[];
}

export interface ModelInfo {
  id: string;
  task: string;
  family: string;
  params_m?: number;
  license: string;
  description: string;
  config?: Record<string, unknown>;
  weights_cached?: boolean;
  available?: boolean;
}

export interface ExportRecord {
  id: string;
  document_id: string;
  format: string;
  filename: string;
  size_bytes: number;
  created_at: string;
}

export type ExportFormat = "xlsx" | "csv" | "json" | "html" | "md" | "parquet";

/* Benchmark JSON is produced by the Python runner and rendered defensively. */
/* eslint-disable @typescript-eslint/no-explicit-any */
export type BenchmarkRun = {
  id: string;
  name: string;
  created: string;
  quick?: boolean;
  environment: Record<string, any>;
  dataset: Record<string, any>;
  experiments: Record<string, any>;
  notes?: string;
  wall_time_s?: number;
};

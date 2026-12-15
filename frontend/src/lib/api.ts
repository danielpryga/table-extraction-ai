import type {
  BenchmarkRun,
  DocumentDetail,
  DocumentOut,
  ExportFormat,
  ExportRecord,
  Job,
  ModelInfo,
  Overview,
  ProcessingOptions,
  Table,
  TableSummary,
  Word,
} from "./types";

const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details?: unknown,
  ) {
    super(message);
  }
}

async function parse(res: Response) {
  if (res.ok) return res;
  let code = `http_${res.status}`;
  let message = res.statusText || "Request failed";
  let details: unknown;
  try {
    const body = await res.json();
    if (body?.error) ({ code, message, details } = body.error);
  } catch {
    /* non-JSON error body */
  }
  throw new ApiError(res.status, code, message, details);
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await parse(await fetch(BASE + path, init));
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const body = (method: string, data: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

export interface Page<T> {
  items: T[];
  total: number;
}

export const api = {
  overview: () => json<Overview>("/stats/overview"),
  models: () => json<ModelInfo[]>("/models"),
  benchmarks: () => json<BenchmarkRun[]>("/benchmarks"),
  trainingRuns: () =>
    json<
      {
        id: string;
        task: string;
        metrics: { epoch: number; train_loss?: number; val_loss?: number }[];
      }[]
    >("/training/runs"),
  ready: () => json<{ status: string }>("/ready"),

  upload(file: File, options: Partial<ProcessingOptions>) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("options", JSON.stringify(options));
    return json<{ document: DocumentOut; job: Job }>("/documents", { method: "POST", body: fd });
  },
  documents: (q = "", limit = 25, offset = 0) =>
    json<Page<DocumentOut>>(
      `/documents?${new URLSearchParams({ q, limit: String(limit), offset: String(offset) })}`,
    ),
  document: (id: string) => json<DocumentDetail>(`/documents/${id}`),
  deleteDocument: (id: string) => json<void>(`/documents/${id}`, { method: "DELETE" }),
  words: (id: string, page: number) => json<Word[]>(`/documents/${id}/pages/${page}/words`),
  pageImageUrl: (id: string, page: number, job?: string) =>
    `${BASE}/documents/${id}/pages/${page}/image${job ? `?job_id=${job}` : ""}`,
  originalUrl: (id: string) => `${BASE}/documents/${id}/file`,
  tables: (docId: string) => json<TableSummary[]>(`/documents/${docId}/tables`),
  table: (id: string) => json<Table>(`/tables/${id}`),
  saveTable: (id: string, payload: unknown) => json<Table>(`/tables/${id}`, body("PUT", payload)),
  patchCell: (tableId: string, cellId: string, patch: { text?: string; needs_review?: boolean }) =>
    json<unknown>(`/tables/${tableId}/cells/${cellId}`, body("PATCH", patch)),
  corrections: (id: string) =>
    json<{ id: string; action: string; detail: Record<string, unknown>; created_at: string }[]>(
      `/tables/${id}/corrections`,
    ),

  jobs: (p: {
    status?: string;
    q?: string;
    sort?: string;
    desc?: boolean;
    limit?: number;
    offset?: number;
  }) => {
    const qs = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => v !== undefined && v !== "" && qs.set(k, String(v)));
    return json<Page<Job>>(`/jobs?${qs}`);
  },
  job: (id: string) => json<Job>(`/jobs/${id}`),
  cancelJob: (id: string) => json<Job>(`/jobs/${id}/cancel`, { method: "POST" }),
  reprocess: (id: string, options?: Partial<ProcessingOptions>) =>
    json<Job>(`/jobs/${id}/reprocess`, options ? body("POST", options) : { method: "POST" }),

  exports: (documentId?: string) =>
    json<{ items: ExportRecord[] }>(`/exports${documentId ? `?document_id=${documentId}` : ""}`),
  async exportDocument(
    docId: string,
    format: ExportFormat,
    tableIds?: string[],
    language?: string,
  ) {
    const res = await parse(
      await fetch(
        `${BASE}/documents/${docId}/exports`,
        body("POST", { format, table_ids: tableIds, language }),
      ),
    );
    const cd = res.headers.get("Content-Disposition") ?? "";
    const m = /filename\*=UTF-8''([^;]+)/.exec(cd);
    return { blob: await res.blob(), filename: m ? decodeURIComponent(m[1]) : `export.${format}` };
  },
};

export function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

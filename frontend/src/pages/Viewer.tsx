import { useQueries, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Download, Eye } from "lucide-react";
import { useCallback, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { PageViewer, type Layers, type OverlayCell } from "@/components/PageViewer";
import { TableEditor } from "@/components/TableEditor";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Select,
  Skeleton,
} from "@/components/ui/primitives";
import { statusTone } from "@/lib/status";
import { api, download } from "@/lib/api";
import type { ExportFormat } from "@/lib/types";
import { bytes, pct } from "@/lib/utils";

const PREVIEW_CHARS = 6000;

const FORMATS: { value: ExportFormat; label: string; single?: boolean }[] = [
  { value: "xlsx", label: "Excel (.xlsx)" },
  { value: "csv", label: "CSV", single: true },
  { value: "json", label: "JSON" },
  { value: "html", label: "HTML" },
  { value: "md", label: "Markdown" },
  { value: "parquet", label: "Parquet", single: true },
];

export default function Viewer() {
  const { docId = "" } = useParams();
  const doc = useQuery({
    queryKey: ["document", docId],
    queryFn: () => api.document(docId),
    refetchInterval: (q) =>
      q.state.data?.jobs.some((j) => ["queued", "running"].includes(j.status)) ? 1500 : false,
  });
  const summaries = useQuery({
    queryKey: ["tables", docId],
    queryFn: () => api.tables(docId),
    enabled: !!doc.data,
  });
  const fullTables = useQueries({
    queries: (summaries.data ?? []).map((t) => ({
      queryKey: ["table", t.id],
      queryFn: () => api.table(t.id),
    })),
  });

  const [pageIndex, setPageIndex] = useState(0);
  const [layers, setLayers] = useState<Layers>({
    tables: true,
    cells: true,
    words: false,
    confidence: true,
  });
  const [chosen, setActive] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [cellsByTable, setCellsByTable] = useState<Record<string, OverlayCell[]>>({});
  const [format, setFormat] = useState<ExportFormat>("xlsx");
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [preview, setPreview] = useState<{
    filename: string;
    size: number;
    text: string | null;
    truncated: boolean;
  } | null>(null);

  const latest = doc.data?.jobs.find((j) => j.status === "succeeded");
  const page = doc.data?.pages.find((p) => p.page_index === pageIndex) ?? doc.data?.pages[0];
  const words = useQuery({
    queryKey: ["words", docId, page?.page_index],
    queryFn: () => api.words(docId, page!.page_index),
    enabled: !!page && layers.words,
  });

  const pageTables = useMemo(
    () => (summaries.data ?? []).filter((t) => t.page_index === page?.page_index),
    [summaries.data, page],
  );
  const active = pageTables.some((t) => t.id === chosen) ? chosen : (pageTables[0]?.id ?? null);

  const setCells = useCallback(
    (id: string) => (c: OverlayCell[]) =>
      setCellsByTable((m) => (m[id] === c ? m : { ...m, [id]: c })),
    [],
  );
  const handlers = useMemo(
    () => Object.fromEntries((summaries.data ?? []).map((t) => [t.id, setCells(t.id)])),
    [summaries.data, setCells],
  );

  if (doc.isError) return <ErrorState error={doc.error} onRetry={() => doc.refetch()} />;
  if (!doc.data)
    return (
      <div className="grid gap-3">
        <Skeleton className="h-10" />
        <Skeleton className="h-[60vh]" />
      </div>
    );

  const d = doc.data;
  const job = d.jobs[0];
  const activeFull = fullTables.find((q) => q.data?.id === active)?.data;
  const overlay = pageTables.map((t) => ({
    id: t.id,
    bbox: t.bbox,
    score: t.detection_score,
    cells: cellsByTable[t.id] ?? [],
  }));
  const fmt = FORMATS.find((f) => f.value === format)!;

  const fetchExport = () =>
    api.exportDocument(
      docId,
      format,
      fmt.single ? (active ? [active] : undefined) : undefined,
      latest?.config.languages?.[0],
    );

  const doExport = async () => {
    setExportErr(null);
    try {
      const { blob, filename } = await fetchExport();
      download(blob, filename);
    } catch (e) {
      setExportErr(e instanceof Error ? e.message : "Export failed");
    }
  };

  const doPreview = async () => {
    setExportErr(null);
    try {
      const { blob, filename } = await fetchExport();
      const textual = ["csv", "json", "html", "md"].includes(format);
      setPreview({
        filename,
        size: blob.size,
        text: textual ? (await blob.text()).slice(0, PREVIEW_CHARS) : null,
        truncated: textual && blob.size > PREVIEW_CHARS,
      });
    } catch (e) {
      setExportErr(e instanceof Error ? e.message : "Preview failed");
    }
  };

  return (
    <div className="grid gap-3">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <Link to="/history" className="text-[12px] text-muted-foreground hover:text-foreground">
            ← History
          </Link>
          <h1 className="flex items-center gap-2 truncate text-[18px] font-semibold">
            {d.filename} {job && <Badge tone={statusTone(job.status)}>{job.status}</Badge>}
          </h1>
          <p className="text-[12px] text-muted-foreground">
            {d.kind?.replace(/_/g, " ")} · {d.n_pages} page{d.n_pages === 1 ? "" : "s"} ·{" "}
            {summaries.data?.length ?? 0} table{summaries.data?.length === 1 ? "" : "s"}
            {latest?.model_version ? ` · ${latest.model_version}` : ""}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Select
            aria-label="Export format"
            value={format}
            onChange={(e) => setFormat(e.target.value as ExportFormat)}
          >
            {FORMATS.map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </Select>
          <Button onClick={doPreview} disabled={!summaries.data?.length}>
            <Eye /> Preview
          </Button>
          <Button variant="primary" onClick={doExport} disabled={!summaries.data?.length}>
            <Download /> Export
          </Button>
        </div>
      </header>
      {exportErr && (
        <p role="alert" className="text-[13px] text-bad">
          {exportErr}
        </p>
      )}
      {preview && (
        <section
          aria-label="Export preview"
          className="rounded-lg border border-border bg-surface"
          data-testid="export-preview"
        >
          <div className="flex items-center justify-between border-b border-border px-3 py-1.5">
            <h2 className="text-[13px] font-semibold">
              Preview: {preview.filename}{" "}
              <span className="num font-normal text-muted-foreground">{bytes(preview.size)}</span>
            </h2>
            <Button size="sm" variant="ghost" onClick={() => setPreview(null)}>
              Close
            </Button>
          </div>
          {preview.text !== null ? (
            <pre className="num max-h-64 overflow-auto p-3 text-[12px] leading-relaxed whitespace-pre-wrap">
              {preview.text}
              {preview.truncated ? "\n…" : ""}
            </pre>
          ) : (
            <p className="p-3 text-[13px] text-muted-foreground">
              Binary format: nothing to show as text. Choose CSV, JSON, HTML or Markdown to preview
              the content, or export to open it in a spreadsheet.
            </p>
          )}
        </section>
      )}
      {fmt.single && (summaries.data?.length ?? 0) > 1 && (
        <p className="text-[12px] text-muted-foreground">
          {fmt.label} exports the table selected on the right.
        </p>
      )}

      {job && ["queued", "running"].includes(job.status) ? (
        <EmptyState title={`Processing… ${Math.round(job.progress * 100)}%`}>
          {job.message}
        </EmptyState>
      ) : job?.status === "failed" ? (
        <div role="alert" className="rounded-lg border border-bad/40 bg-bad/8 p-4">
          <p className="font-medium text-bad">Processing failed ({job.error_code})</p>
          <p className="text-[13px]">{job.error}</p>
        </div>
      ) : !page ? (
        <EmptyState title="Nothing to show">This document has no processed pages.</EmptyState>
      ) : (
        <div className="grid h-[calc(100vh-170px)] min-h-[520px] gap-3 lg:grid-cols-2">
          <section
            className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-border bg-surface"
            aria-label="Original document"
          >
            <div className="flex items-center justify-between border-b border-border px-3 py-1.5">
              <h2 className="text-[13px] font-semibold">Document</h2>
              <div className="flex items-center gap-1">
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label="Previous page"
                  disabled={pageIndex <= 0}
                  onClick={() => setPageIndex(pageIndex - 1)}
                >
                  <ChevronLeft />
                </Button>
                <span className="num text-[12px]" aria-live="polite">
                  Page {page.page_index + 1} / {d.n_pages}
                </span>
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label="Next page"
                  disabled={pageIndex >= (d.n_pages ?? 1) - 1}
                  onClick={() => setPageIndex(pageIndex + 1)}
                >
                  <ChevronRight />
                </Button>
              </div>
            </div>
            <div className="min-h-0 flex-1">
              <PageViewer
                docId={docId}
                jobId={latest?.id}
                page={page}
                isPdf={d.mime === "application/pdf"}
                tables={overlay}
                words={words.data ?? []}
                layers={layers}
                onLayers={setLayers}
                selectedKey={selected}
                onSelect={(t, k) => {
                  setActive(t);
                  setSelected(k);
                }}
                activeTable={active}
                onActiveTable={setActive}
              />
            </div>
          </section>

          <section
            className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-border bg-surface"
            aria-label="Extracted table"
          >
            <div className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-1.5">
              <h2 className="text-[13px] font-semibold">Extracted table</h2>
              {pageTables.map((t, i) => (
                <Button
                  key={t.id}
                  size="sm"
                  variant={t.id === active ? "primary" : "outline"}
                  onClick={() => setActive(t.id)}
                  aria-pressed={t.id === active}
                >
                  Table {i + 1}
                  {t.review_count > 0 && (
                    <span className="num rounded-sm bg-warn/20 px-1 text-warn">
                      {t.review_count}
                    </span>
                  )}
                </Button>
              ))}
              {activeFull && (
                <span className="num ml-auto text-[12px] text-muted-foreground">
                  detect {pct(activeFull.detection_score, 0)} · structure{" "}
                  {pct(activeFull.structure_score, 0)}
                </span>
              )}
            </div>
            <div className="min-h-0 flex-1">
              {pageTables.length === 0 ? (
                <EmptyState title="No tables detected on this page">
                  Try lowering the detection threshold and reprocessing from the History page.
                </EmptyState>
              ) : activeFull && handlers[activeFull.id] ? (
                <TableEditor
                  key={activeFull.id}
                  table={activeFull}
                  selectedKey={selected}
                  onSelect={setSelected}
                  onCells={handlers[activeFull.id]}
                />
              ) : (
                <div className="p-4">
                  <Skeleton className="h-40" />
                </div>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

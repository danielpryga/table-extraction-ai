import { Minus, Plus, ScanText } from "lucide-react";
import { Suspense, lazy, useMemo, useState } from "react";
const PdfPage = lazy(() => import("@/components/PdfPage").then((m) => ({ default: m.PdfPage })));
import { Button } from "@/components/ui/primitives";
import { confidenceVar } from "@/lib/status";
import { api } from "@/lib/api";
import type { BBox, PageInfo, Word } from "@/lib/types";
import { cn } from "@/lib/utils";

export interface OverlayCell {
  key: string;
  bbox: BBox;
  confidence: number;
  needsReview: boolean;
  text: string;
}
export interface OverlayTable {
  id: string;
  bbox: BBox;
  score: number;
  cells: OverlayCell[];
}
export interface Layers {
  tables: boolean;
  cells: boolean;
  words: boolean;
  confidence: boolean;
}

interface Props {
  docId: string;
  jobId?: string;
  page: PageInfo;
  isPdf: boolean;
  tables: OverlayTable[];
  words: Word[];
  layers: Layers;
  onLayers: (l: Layers) => void;
  selectedKey: string | null;
  onSelect: (tableId: string, key: string) => void;
  activeTable: string | null;
  onActiveTable: (id: string) => void;
}

export function PageViewer(p: Props) {
  const [zoom, setZoom] = useState(1);
  const [source, setSource] = useState<"image" | "pdf">("image");
  const { width, height } = p.page;
  const canPdf = p.isPdf && p.page.has_text_layer;
  const toggles: [keyof Layers, string][] = [
    ["tables", "Tables"],
    ["cells", "Cells"],
    ["words", "OCR words"],
    ["confidence", "Confidence"],
  ];

  const cells = useMemo(
    () => p.tables.flatMap((t) => t.cells.map((c) => ({ ...c, tableId: t.id }))),
    [p.tables],
  );

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div
        className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-2"
        role="toolbar"
        aria-label="Viewer controls"
      >
        {toggles.map(([k, label]) => (
          <label
            key={k}
            className={cn(
              "flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-1 text-[12px]",
              p.layers[k]
                ? "border-primary/50 bg-primary/8 text-primary"
                : "border-border text-muted-foreground",
            )}
          >
            <input
              type="checkbox"
              className="sr-only"
              checked={p.layers[k]}
              onChange={(e) => p.onLayers({ ...p.layers, [k]: e.target.checked })}
            />
            {label}
          </label>
        ))}
        {canPdf && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setSource(source === "image" ? "pdf" : "image")}
            aria-pressed={source === "pdf"}
          >
            <ScanText /> {source === "pdf" ? "PDF.js render" : "Working image"}
          </Button>
        )}
        <div className="ml-auto flex items-center gap-1">
          <Button
            size="icon"
            variant="ghost"
            aria-label="Zoom out"
            onClick={() => setZoom((z) => Math.max(0.4, +(z - 0.2).toFixed(1)))}
          >
            <Minus />
          </Button>
          <span className="num w-12 text-center text-[12px]" aria-live="polite">
            {Math.round(zoom * 100)}%
          </span>
          <Button
            size="icon"
            variant="ghost"
            aria-label="Zoom in"
            onClick={() => setZoom((z) => Math.min(3, +(z + 0.2).toFixed(1)))}
          >
            <Plus />
          </Button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-auto bg-muted/60 p-3" data-testid="page-scroll">
        <div
          className="relative mx-auto bg-white shadow-sm"
          style={{ width: `${zoom * 100}%`, maxWidth: "none", aspectRatio: `${width} / ${height}` }}
        >
          {source === "pdf" && canPdf ? (
            <Suspense
              fallback={
                <div role="status" className="p-4 text-[13px] text-muted-foreground">
                  Loading PDF viewer…
                </div>
              }
            >
              <PdfPage url={api.originalUrl(p.docId)} pageIndex={p.page.page_index} />
            </Suspense>
          ) : (
            <img
              src={api.pageImageUrl(p.docId, p.page.page_index, p.jobId)}
              alt={`Page ${p.page.page_index + 1}`}
              className="absolute inset-0 size-full select-none"
              draggable={false}
            />
          )}
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="absolute inset-0 size-full"
            role="group"
            aria-label="Detected structure overlay"
          >
            {p.layers.tables &&
              p.tables.map((t) => (
                <g key={t.id}>
                  <rect
                    x={t.bbox[0]}
                    y={t.bbox[1]}
                    width={t.bbox[2] - t.bbox[0]}
                    height={t.bbox[3] - t.bbox[1]}
                    fill="none"
                    stroke="var(--primary)"
                    strokeWidth={p.activeTable === t.id ? 5 : 3}
                    vectorEffect="non-scaling-stroke"
                  />
                  <foreignObject
                    x={t.bbox[0]}
                    y={Math.max(0, t.bbox[1] - 46)}
                    width={420}
                    height={44}
                    style={{ pointerEvents: "none" }}
                  >
                    <span
                      className="num inline-block rounded-sm bg-primary px-1.5 py-0.5 text-[11px] text-primary-foreground"
                      style={{ fontSize: 22 }}
                    >
                      table {(t.score * 100).toFixed(0)}%
                    </span>
                  </foreignObject>
                  <rect
                    x={t.bbox[0]}
                    y={t.bbox[1]}
                    width={t.bbox[2] - t.bbox[0]}
                    height={t.bbox[3] - t.bbox[1]}
                    fill="transparent"
                    onClick={() => p.onActiveTable(t.id)}
                    style={{ cursor: "pointer", pointerEvents: p.layers.cells ? "none" : "all" }}
                  />
                </g>
              ))}
            {p.layers.words &&
              p.words.map((w, i) => (
                <rect
                  key={i}
                  x={w.bbox[0]}
                  y={w.bbox[1]}
                  width={w.bbox[2] - w.bbox[0]}
                  height={w.bbox[3] - w.bbox[1]}
                  fill="none"
                  stroke={confidenceVar(w.confidence)}
                  strokeWidth={1}
                  vectorEffect="non-scaling-stroke"
                  strokeDasharray="3 2"
                >
                  <title>{`${w.text} (${(w.confidence * 100).toFixed(0)}%)`}</title>
                </rect>
              ))}
            {p.layers.cells &&
              cells.map((c) => {
                const sel = c.key === p.selectedKey;
                const color = confidenceVar(c.confidence);
                return (
                  <rect
                    key={c.key}
                    data-testid={`ov-${c.key}`}
                    data-selected={sel}
                    x={c.bbox[0]}
                    y={c.bbox[1]}
                    width={c.bbox[2] - c.bbox[0]}
                    height={c.bbox[3] - c.bbox[1]}
                    fill={
                      sel ? "var(--primary)" : p.layers.confidence && c.text ? color : "transparent"
                    }
                    fillOpacity={sel ? 0.22 : 0.16}
                    stroke={sel ? "var(--primary)" : c.needsReview ? "var(--warn)" : color}
                    strokeWidth={sel ? 3 : c.needsReview ? 2 : 1}
                    vectorEffect="non-scaling-stroke"
                    style={{ cursor: "pointer" }}
                    onClick={() => p.onSelect(c.tableId, c.key)}
                  >
                    <title>{`${c.text || "(empty)"} — confidence ${(c.confidence * 100).toFixed(0)}%${c.needsReview ? " — needs review" : ""}`}</title>
                  </rect>
                );
              })}
          </svg>
        </div>
      </div>
      <div
        className="flex items-center gap-4 border-t border-border px-3 py-1.5 text-[11.5px] text-muted-foreground"
        aria-label="Confidence legend"
      >
        {(
          [
            ["ok", "≥ 90%"],
            ["warn", "70–90%"],
            ["bad", "< 70%"],
          ] as const
        ).map(([k, l]) => (
          <span key={k} className="flex items-center gap-1.5">
            <i className="inline-block size-2.5 rounded-sm" style={{ background: `var(--${k})` }} />
            {l}
          </span>
        ))}
        <span className="ml-auto num">
          {width}×{height}px @ {Math.round(p.page.dpi)} dpi
        </span>
      </div>
    </div>
  );
}

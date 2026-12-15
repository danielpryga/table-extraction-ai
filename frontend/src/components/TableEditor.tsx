import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowDownToLine,
  ArrowLeftToLine,
  ArrowRightToLine,
  ArrowUpToLine,
  CheckCheck,
  Columns2,
  Merge,
  Redo2,
  Save,
  Split,
  Trash2,
  Undo2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button } from "@/components/ui/primitives";
import { confidenceVar } from "@/lib/status";
import { ApiError, api } from "@/lib/api";
import {
  changedCount,
  commit,
  deleteCol,
  deleteRow,
  fromServer,
  type Grid,
  type History,
  insertCol,
  insertRow,
  isValid,
  mergeCells,
  redo,
  setHeaderRows,
  setText,
  sortedCells,
  splitCell,
  startHistory,
  toPayload,
  undo,
} from "@/lib/tableOps";
import type { Table } from "@/lib/types";
import { cn, pct } from "@/lib/utils";
import type { OverlayCell } from "@/components/PageViewer";

interface Props {
  table: Table;
  selectedKey: string | null;
  onSelect: (key: string) => void;
  onCells: (cells: OverlayCell[]) => void;
}

const TYPE_LABEL: Record<string, string> = {
  integer: "int",
  decimal: "dec",
  currency: "cur",
  percentage: "pct",
  date: "date",
  text: "text",
  empty: "—",
};

export function TableEditor({ table, selectedKey, onSelect, onCells }: Props) {
  const qc = useQueryClient();
  const [hist, setHist] = useState<History<Grid>>(() => startHistory(fromServer(table)));
  const [multi, setMulti] = useState<string[]>([]);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [compare, setCompare] = useState(false);
  const [notice, setNotice] = useState<{ tone: "ok" | "bad"; text: string } | null>(null);
  const baseline = useRef(table.version);
  const g = hist.present;

  // Reset when the server copy changes (save, reprocess, other table).
  const [seen, setSeen] = useState(table);
  if (seen !== table) {
    setSeen(table);
    setHist(startHistory(fromServer(table)));
    setMulti([]);
    setEditing(null);
  }
  useEffect(() => {
    baseline.current = table.version;
  }, [table]);

  const apply = useCallback((next: Grid | null, failMsg?: string) => {
    if (next === null && failMsg) setNotice({ tone: "bad", text: failMsg });
    else setNotice(null);
    setHist((h) => commit(h, next));
  }, []);

  useEffect(() => {
    onCells(
      g.cells
        .filter((c) => c.bbox)
        .map((c) => ({
          key: c.key,
          bbox: c.bbox!,
          confidence: c.confidence,
          needsReview: c.needsReview,
          text: c.text,
        })),
    );
  }, [g, onCells]);

  const selected = g.cells.find((c) => c.key === selectedKey) ?? null;
  const dirty = hist.past.length > 0;
  const review = useMemo(() => sortedCells(g).filter((c) => c.needsReview), [g]);
  const rows = useMemo(() => {
    const out: ReturnType<typeof sortedCells>[] = Array.from({ length: g.nRows }, () => []);
    sortedCells(g).forEach((c) => out[c.row]?.push(c));
    return out;
  }, [g]);

  const save = useMutation({
    mutationFn: () => api.saveTable(table.id, toPayload(g, baseline.current)),
    onSuccess: (t) => {
      qc.setQueryData(["table", t.id], t);
      qc.invalidateQueries({ queryKey: ["tables"] });
      setNotice({ tone: "ok", text: "Changes saved." });
    },
    onError: (e) =>
      setNotice({
        tone: "bad",
        text:
          e instanceof ApiError
            ? e.code === "version_conflict"
              ? "Someone else changed this table. Reload to continue."
              : e.message
            : "Save failed",
      }),
  });

  const reviewed = useMutation({
    mutationFn: (c: { id: string }) => api.patchCell(table.id, c.id, { needs_review: false }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["table", table.id] }),
  });

  const commitEdit = () => {
    if (editing !== null) apply(setText(g, editing, draft));
    setEditing(null);
  };
  const pick = (key: string, extend: boolean) => {
    onSelect(key);
    setMulti((m) =>
      extend ? (m.includes(key) ? m.filter((k) => k !== key) : [...m, key]) : [key],
    );
  };
  const nextReview = () => {
    if (!review.length) return;
    const i = review.findIndex((c) => c.key === selectedKey);
    const n = review[(i + 1) % review.length];
    pick(n.key, false);
  };

  // Keyboard shortcuts: undo/redo
  const onKey = (e: React.KeyboardEvent) => {
    if (editing !== null) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      setHist((h) => (e.shiftKey ? redo(h) : undo(h)));
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
      e.preventDefault();
      setHist(redo);
    } else if (e.key === "Enter" && selected) {
      setEditing(selected.key);
      setDraft(selected.text);
    }
  };

  const tb = (label: string, icon: React.ReactNode, fn: () => void, disabled = false) => (
    <Button
      size="icon"
      variant="ghost"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={fn}
    >
      {icon}
    </Button>
  );

  return (
    <div className="flex h-full min-h-0 flex-col" onKeyDown={onKey}>
      <div
        className="flex flex-wrap items-center gap-0.5 border-b border-border px-2 py-1.5"
        role="toolbar"
        aria-label="Table editing tools"
      >
        {tb("Undo", <Undo2 />, () => setHist(undo), !hist.past.length)}
        {tb("Redo", <Redo2 />, () => setHist(redo), !hist.future.length)}
        <span className="mx-1 h-5 w-px bg-border" />
        {tb(
          "Insert row above",
          <ArrowUpToLine />,
          () => selected && apply(insertRow(g, selected.row)),
          !selected,
        )}
        {tb(
          "Insert row below",
          <ArrowDownToLine />,
          () => selected && apply(insertRow(g, selected.row + selected.rowSpan)),
          !selected,
        )}
        {tb(
          "Delete row",
          <Trash2 />,
          () => selected && apply(deleteRow(g, selected.row)),
          !selected || g.nRows <= 1,
        )}
        <span className="mx-1 h-5 w-px bg-border" />
        {tb(
          "Insert column left",
          <ArrowLeftToLine />,
          () => selected && apply(insertCol(g, selected.col)),
          !selected,
        )}
        {tb(
          "Insert column right",
          <ArrowRightToLine />,
          () => selected && apply(insertCol(g, selected.col + selected.colSpan)),
          !selected,
        )}
        {tb(
          "Delete column",
          <Columns2 />,
          () => selected && apply(deleteCol(g, selected.col)),
          !selected || g.nCols <= 1,
        )}
        <span className="mx-1 h-5 w-px bg-border" />
        {tb(
          "Merge selected cells",
          <Merge />,
          () =>
            apply(
              mergeCells(g, multi),
              "Select a complete rectangle of cells (Ctrl/Shift+click) to merge.",
            ),
          multi.length < 2,
        )}
        {tb(
          "Split cell",
          <Split />,
          () => selected && apply(splitCell(g, selected.key), "This cell is not merged."),
          !selected,
        )}
        <label className="ml-2 flex items-center gap-1.5 text-[12px] text-muted-foreground">
          Header rows
          <input
            aria-label="Header rows"
            type="number"
            min={0}
            max={g.nRows}
            value={g.headerRows}
            className="num h-7 w-12 rounded-md border border-border bg-surface px-1.5"
            onChange={(e) =>
              apply(
                setHeaderRows(g, Number(e.target.value)),
                "A merged cell crosses that boundary; split it first.",
              )
            }
          />
        </label>
        <label className="ml-2 flex items-center gap-1.5 text-[12px] text-muted-foreground">
          <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
          Compare original
        </label>
        <div className="ml-auto flex items-center gap-2">
          {review.length > 0 && (
            <Button size="sm" onClick={nextReview}>
              <AlertTriangle className="text-warn" /> Review ({review.length})
            </Button>
          )}
          <Button
            size="sm"
            variant="primary"
            disabled={!dirty || save.isPending || !isValid(g)}
            onClick={() => save.mutate()}
          >
            <Save /> {save.isPending ? "Saving…" : "Save changes"}
          </Button>
        </div>
      </div>

      {notice && (
        <p
          role="status"
          className={cn(
            "border-b border-border px-3 py-1.5 text-[12.5px]",
            notice.tone === "ok" ? "text-ok" : "text-bad",
          )}
        >
          {notice.text}
        </p>
      )}

      <div className="min-h-0 flex-1 overflow-auto p-3">
        <table
          className="w-full border-separate border-spacing-0 text-[13px]"
          data-testid="editor-table"
          aria-label="Reconstructed table"
        >
          <thead>
            <tr>
              {Array.from({ length: g.nCols }, (_, c) => (
                <th
                  key={c}
                  scope="col"
                  className="border-b border-border pb-1 text-left font-normal"
                >
                  <Badge
                    className="num"
                    title={`Inferred column type: ${table.column_types[c] ?? "unknown"}`}
                  >
                    {TYPE_LABEL[table.column_types[c] ?? "text"] ?? "text"}
                  </Badge>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((cells, r) => (
              <tr key={r}>
                {cells.map((c) => {
                  const isSel = c.key === selectedKey,
                    inMulti = multi.includes(c.key);
                  const changed = c.text !== c.originalText;
                  const Tag = c.isHeader || c.isRowHeader ? "th" : "td";
                  return (
                    <Tag
                      key={c.key}
                      data-testid={`cell-${c.key}`}
                      data-selected={isSel}
                      data-review={c.needsReview}
                      scope={c.isHeader ? "col" : undefined}
                      rowSpan={c.rowSpan}
                      colSpan={c.colSpan}
                      aria-selected={isSel}
                      onClick={(e) => pick(c.key, e.ctrlKey || e.metaKey || e.shiftKey)}
                      onDoubleClick={() => {
                        setEditing(c.key);
                        setDraft(c.text);
                      }}
                      title={
                        c.needsReview
                          ? c.reviewReasons.join("; ")
                          : `Confidence ${pct(c.confidence, 0)}`
                      }
                      className={cn(
                        "relative min-w-16 cursor-cell border-b border-r border-border px-2 py-1.5 align-top",
                        c.isHeader || c.isRowHeader ? "bg-muted font-semibold" : "bg-surface",
                        (c.rowSpan > 1 || c.colSpan > 1) &&
                          "outline-1 -outline-offset-2 outline-dashed outline-primary/50",
                        c.needsReview && "bg-warn/10",
                        changed && "bg-info/8",
                        inMulti && "bg-primary/14",
                        isSel && "outline-2 -outline-offset-2 outline-primary",
                      )}
                      style={{
                        boxShadow:
                          c.confidence > 0
                            ? `inset 3px 0 0 ${confidenceVar(c.confidence)}`
                            : undefined,
                      }}
                    >
                      {editing === c.key ? (
                        <input
                          autoFocus
                          aria-label={`Edit cell row ${c.row + 1} column ${c.col + 1}`}
                          value={draft}
                          onChange={(e) => setDraft(e.target.value)}
                          onBlur={commitEdit}
                          onKeyDown={(e) => {
                            e.stopPropagation();
                            if (e.key === "Enter") commitEdit();
                            if (e.key === "Escape") setEditing(null);
                          }}
                          className="w-full rounded-sm border border-primary bg-background px-1 text-[13px]"
                        />
                      ) : (
                        <span className={cn(!c.text && "text-muted-foreground")}>
                          {c.text || " "}
                        </span>
                      )}
                      {compare && changed && (
                        <span
                          className="mt-0.5 block text-[11px] text-muted-foreground line-through"
                          data-testid="original-text"
                        >
                          {c.originalText || "(empty)"}
                        </span>
                      )}
                      {c.needsReview && (
                        <AlertTriangle
                          aria-label="Needs review"
                          className="absolute top-1 right-1 size-3 text-warn"
                        />
                      )}
                    </Tag>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <footer className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-border px-3 py-1.5 text-[12px] text-muted-foreground">
        <span className="num">
          {g.nRows}×{g.nCols}
        </span>
        <span>{changedCount(g)} cells differ from extraction</span>
        {selected && (
          <>
            <span className="num">confidence {pct(selected.confidence, 0)}</span>
            <span>type {selected.dataType}</span>
            {selected.needsReview && selected.id && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => reviewed.mutate({ id: selected.id! })}
              >
                <CheckCheck /> Mark reviewed
              </Button>
            )}
            {selected.needsReview && (
              <span className="text-warn">{selected.reviewReasons.join("; ") || "flagged"}</span>
            )}
          </>
        )}
        {table.warnings.length > 0 && <span className="text-warn">{table.warnings[0]}</span>}
      </footer>
    </div>
  );
}

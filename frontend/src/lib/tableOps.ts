/** Pure grid operations for the table editor. No React, no I/O: fully unit-tested. */
import type { BBox, Cell } from "./types";

export interface EditCell {
  key: string; // stable client key (server id, or generated for new cells)
  id?: string;
  row: number;
  col: number;
  rowSpan: number;
  colSpan: number;
  text: string;
  originalText: string;
  confidence: number;
  isHeader: boolean;
  isRowHeader: boolean;
  dataType: string;
  needsReview: boolean;
  reviewReasons: string[];
  bbox?: BBox;
}

export interface Grid {
  nRows: number;
  nCols: number;
  headerRows: number;
  cells: EditCell[];
}

let counter = 0;
const newKey = () => `n${++counter}`;

export function fromServer(t: {
  n_rows: number;
  n_cols: number;
  header_rows: number;
  cells: Cell[];
}): Grid {
  return {
    nRows: t.n_rows,
    nCols: t.n_cols,
    headerRows: t.header_rows,
    cells: t.cells.map((c) => ({
      key: c.id,
      id: c.id,
      row: c.row,
      col: c.col,
      rowSpan: c.row_span,
      colSpan: c.col_span,
      text: c.text,
      originalText: c.original_text,
      confidence: c.confidence,
      isHeader: c.is_header,
      isRowHeader: c.is_row_header,
      dataType: c.data_type,
      needsReview: c.needs_review,
      reviewReasons: c.review_reasons,
      bbox: c.bbox,
    })),
  };
}

export function toPayload(g: Grid, expectedVersion?: number) {
  return {
    n_rows: g.nRows,
    n_cols: g.nCols,
    header_rows: g.headerRows,
    expected_version: expectedVersion,
    cells: g.cells.map((c) => ({
      id: c.id,
      row: c.row,
      col: c.col,
      row_span: c.rowSpan,
      col_span: c.colSpan,
      text: c.text,
      is_row_header: c.isRowHeader,
      bbox: c.bbox,
    })),
  };
}

const blank = (row: number, col: number, g: Grid): EditCell => ({
  key: newKey(),
  row,
  col,
  rowSpan: 1,
  colSpan: 1,
  text: "",
  originalText: "",
  confidence: 0,
  isHeader: row < g.headerRows,
  isRowHeader: false,
  dataType: "empty",
  needsReview: false,
  reviewReasons: [],
});

const covers = (c: EditCell, r: number, k: number) =>
  r >= c.row && r < c.row + c.rowSpan && k >= c.col && k < c.col + c.colSpan;

/** Every grid position is covered exactly once. */
export function isValid(g: Grid): boolean {
  const seen = new Set<string>();
  for (const c of g.cells) {
    if (c.row < 0 || c.col < 0 || c.row + c.rowSpan > g.nRows || c.col + c.colSpan > g.nCols)
      return false;
    for (let r = c.row; r < c.row + c.rowSpan; r++)
      for (let k = c.col; k < c.col + c.colSpan; k++) {
        const id = `${r},${k}`;
        if (seen.has(id)) return false;
        seen.add(id);
      }
  }
  return seen.size === g.nRows * g.nCols;
}

function refreshHeaders(g: Grid): Grid {
  return {
    ...g,
    cells: g.cells.map((c) =>
      c.isHeader === c.row < g.headerRows ? c : { ...c, isHeader: c.row < g.headerRows },
    ),
  };
}

export function setText(g: Grid, key: string, text: string): Grid {
  return {
    ...g,
    cells: g.cells.map((c) =>
      c.key === key ? { ...c, text, needsReview: false, reviewReasons: [] } : c,
    ),
  };
}

export function insertRow(g: Grid, at: number): Grid {
  const cells: EditCell[] = [];
  for (const c of g.cells) {
    if (c.row >= at) cells.push({ ...c, row: c.row + 1 });
    else if (c.row + c.rowSpan > at)
      cells.push({ ...c, rowSpan: c.rowSpan + 1 }); // span crosses the new row
    else cells.push(c);
  }
  const next: Grid = {
    ...g,
    nRows: g.nRows + 1,
    headerRows: at < g.headerRows ? g.headerRows + 1 : g.headerRows,
    cells,
  };
  for (let k = 0; k < g.nCols; k++)
    if (!cells.some((c) => c.row < at && c.row + c.rowSpan > at && covers(c, at, k)))
      next.cells.push(blank(at, k, next));
  return refreshHeaders(next);
}

export function deleteRow(g: Grid, at: number): Grid {
  if (g.nRows <= 1) return g;
  const cells: EditCell[] = [];
  for (const c of g.cells) {
    if (c.row === at) {
      if (c.rowSpan > 1) cells.push({ ...c, rowSpan: c.rowSpan - 1 }); // anchor survives in the next row
    } else if (c.row < at && c.row + c.rowSpan > at) cells.push({ ...c, rowSpan: c.rowSpan - 1 });
    else if (c.row > at) cells.push({ ...c, row: c.row - 1 });
    else cells.push(c);
  }
  return refreshHeaders({
    ...g,
    nRows: g.nRows - 1,
    headerRows: at < g.headerRows ? g.headerRows - 1 : g.headerRows,
    cells,
  });
}

export function insertCol(g: Grid, at: number): Grid {
  const cells: EditCell[] = [];
  for (const c of g.cells) {
    if (c.col >= at) cells.push({ ...c, col: c.col + 1 });
    else if (c.col + c.colSpan > at) cells.push({ ...c, colSpan: c.colSpan + 1 });
    else cells.push(c);
  }
  const next: Grid = { ...g, nCols: g.nCols + 1, cells };
  for (let r = 0; r < g.nRows; r++)
    if (!cells.some((c) => c.col < at && c.col + c.colSpan > at && covers(c, r, at)))
      next.cells.push(blank(r, at, next));
  return next;
}

export function deleteCol(g: Grid, at: number): Grid {
  if (g.nCols <= 1) return g;
  const cells: EditCell[] = [];
  for (const c of g.cells) {
    if (c.col === at) {
      if (c.colSpan > 1) cells.push({ ...c, colSpan: c.colSpan - 1 });
    } else if (c.col < at && c.col + c.colSpan > at) cells.push({ ...c, colSpan: c.colSpan - 1 });
    else if (c.col > at) cells.push({ ...c, col: c.col - 1 });
    else cells.push(c);
  }
  return { ...g, nCols: g.nCols - 1, cells };
}

function unionBox(boxes: (BBox | undefined)[]): BBox | undefined {
  const b = boxes.filter((x): x is BBox => !!x);
  if (b.length !== boxes.length || !b.length) return undefined; // unknown geometry: let the server approximate
  return [
    Math.min(...b.map((x) => x[0])),
    Math.min(...b.map((x) => x[1])),
    Math.max(...b.map((x) => x[2])),
    Math.max(...b.map((x) => x[3])),
  ];
}

/** Merge a rectangular selection into one cell. Returns null if the selection is not a full rectangle. */
export function mergeCells(g: Grid, keys: string[]): Grid | null {
  const sel = g.cells.filter((c) => keys.includes(c.key));
  if (sel.length < 2) return null;
  const r0 = Math.min(...sel.map((c) => c.row)),
    c0 = Math.min(...sel.map((c) => c.col));
  const r1 = Math.max(...sel.map((c) => c.row + c.rowSpan)),
    c1 = Math.max(...sel.map((c) => c.col + c.colSpan));
  const area = sel.reduce((a, c) => a + c.rowSpan * c.colSpan, 0);
  if (area !== (r1 - r0) * (c1 - c0)) return null; // holes or cells outside the rectangle
  const ordered = [...sel].sort((a, b) => a.row - b.row || a.col - b.col);
  const first = ordered[0];
  const merged: EditCell = {
    ...first,
    row: r0,
    col: c0,
    rowSpan: r1 - r0,
    colSpan: c1 - c0,
    text: ordered
      .map((c) => c.text.trim())
      .filter(Boolean)
      .join(" "),
    needsReview: ordered.some((c) => c.needsReview),
    reviewReasons: ordered.flatMap((c) => c.reviewReasons),
    bbox: unionBox(ordered.map((c) => c.bbox)),
  };
  return { ...g, cells: [...g.cells.filter((c) => !keys.includes(c.key)), merged] };
}

export function splitCell(g: Grid, key: string): Grid | null {
  const c = g.cells.find((x) => x.key === key);
  if (!c || (c.rowSpan === 1 && c.colSpan === 1)) return null;
  const rest = g.cells.filter((x) => x.key !== key);
  const out: EditCell[] = [{ ...c, rowSpan: 1, colSpan: 1 }];
  for (let r = c.row; r < c.row + c.rowSpan; r++)
    for (let k = c.col; k < c.col + c.colSpan; k++)
      if (r !== c.row || k !== c.col) out.push(blank(r, k, g));
  return { ...g, cells: [...rest, ...out] };
}

export function setHeaderRows(g: Grid, n: number): Grid {
  const rows = Math.max(0, Math.min(n, g.nRows));
  // a span must not straddle the header boundary
  if (g.cells.some((c) => c.row < rows && c.row + c.rowSpan > rows)) return g;
  return refreshHeaders({ ...g, headerRows: rows });
}

export function sortedCells(g: Grid): EditCell[] {
  return [...g.cells].sort((a, b) => a.row - b.row || a.col - b.col);
}

export function changedCount(g: Grid): number {
  return g.cells.filter((c) => c.text !== c.originalText).length;
}

// ---- undo / redo -------------------------------------------------------------------------

export interface History<T> {
  past: T[];
  present: T;
  future: T[];
}
export const startHistory = <T>(present: T): History<T> => ({ past: [], present, future: [] });
export function commit<T>(h: History<T>, next: T | null): History<T> {
  if (next === null || next === h.present) return h;
  return { past: [...h.past.slice(-99), h.present], present: next, future: [] };
}
export const undo = <T>(h: History<T>): History<T> =>
  h.past.length
    ? {
        past: h.past.slice(0, -1),
        present: h.past[h.past.length - 1],
        future: [h.present, ...h.future],
      }
    : h;
export const redo = <T>(h: History<T>): History<T> =>
  h.future.length
    ? { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) }
    : h;

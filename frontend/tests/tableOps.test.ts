import { describe, expect, it } from "vitest";
import {
  changedCount,
  commit,
  deleteCol,
  deleteRow,
  fromServer,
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
import { table } from "./fixtures";

const grid = () => fromServer(table());
const key = (g: ReturnType<typeof grid>, r: number, c: number) =>
  g.cells.find((x) => x.row === r && x.col === c)!.key;

describe("tableOps", () => {
  it("round-trips the server grid and is valid", () => {
    const g = grid();
    expect(g.nRows).toBe(3);
    expect(isValid(g)).toBe(true);
  });

  it("detects overlapping, missing and out-of-range cells", () => {
    const g = grid();
    expect(isValid({ ...g, cells: g.cells.slice(1) })).toBe(false);
    expect(isValid({ ...g, cells: [...g.cells, { ...g.cells[0], key: "dup" }] })).toBe(false);
    expect(isValid({ ...g, nRows: 2 })).toBe(false);
  });

  it("edits text, clears the review flag, and counts changes", () => {
    const g = grid();
    const g2 = setText(g, "c11", "1.25");
    const edited = g2.cells.find((c) => c.key === "c11")!;
    expect(edited.text).toBe("1.25");
    expect(edited.needsReview).toBe(false);
    expect(changedCount(g2)).toBe(1);
    expect(changedCount(g)).toBe(0);
  });

  it("inserts and deletes rows keeping the grid valid", () => {
    const g = insertRow(grid(), 1);
    expect(g.nRows).toBe(4);
    expect(isValid(g)).toBe(true);
    const back = deleteRow(g, 1);
    expect(back.nRows).toBe(3);
    expect(isValid(back)).toBe(true);
  });

  it("inserts and deletes columns keeping the grid valid", () => {
    const g = insertCol(grid(), 2);
    expect(g.nCols).toBe(3);
    expect(isValid(g)).toBe(true);
    const back = deleteCol(g, 0);
    expect(back.nCols).toBe(2);
    expect(isValid(back)).toBe(true);
  });

  it("merges a full rectangle, unions boxes, joins text; rejects holes", () => {
    const g = grid();
    const m = mergeCells(g, [key(g, 1, 0), key(g, 1, 1)])!;
    expect(isValid(m)).toBe(true);
    const merged = m.cells.find((c) => c.colSpan === 2)!;
    expect(merged.text).toBe("Bolt 1.20");
    expect(merged.bbox).toEqual([0, 30, 200, 60]);
    expect(merged.needsReview).toBe(true);
    expect(mergeCells(g, [key(g, 0, 0), key(g, 2, 1)])).toBeNull(); // diagonal = hole
    expect(mergeCells(g, [key(g, 0, 0)])).toBeNull();
  });

  it("splits a merged cell back into a valid grid", () => {
    const g = grid();
    const m = mergeCells(g, [key(g, 1, 0), key(g, 1, 1)])!;
    const s = splitCell(m, m.cells.find((c) => c.colSpan === 2)!.key)!;
    expect(isValid(s)).toBe(true);
    expect(s.cells).toHaveLength(6);
    expect(splitCell(g, "c00")).toBeNull();
  });

  it("refuses a header boundary through a span and updates is_header", () => {
    const g = grid();
    const m = mergeCells(g, [key(g, 0, 0), key(g, 1, 0)])!;
    expect(setHeaderRows(m, 1)).toBe(m);
    const h = setHeaderRows(g, 2);
    expect(h.headerRows).toBe(2);
    expect(h.cells.filter((c) => c.isHeader)).toHaveLength(4);
    expect(setHeaderRows(g, 99).headerRows).toBe(3);
  });

  it("builds the save payload with expected_version", () => {
    const p = toPayload(grid(), 4);
    expect(p.expected_version).toBe(4);
    expect(p.cells).toHaveLength(6);
    expect(p.cells[0]).toMatchObject({ id: "c00", row: 0, col: 0, row_span: 1, text: "Item" });
  });

  it("sorts cells in reading order", () => {
    const g = grid();
    const shuffled = { ...g, cells: [...g.cells].reverse() };
    expect(sortedCells(shuffled).map((c) => c.key)).toEqual([
      "c00",
      "c01",
      "c10",
      "c11",
      "c20",
      "c21",
    ]);
  });

  it("supports undo/redo and drops redo after a new edit", () => {
    let h = startHistory(grid());
    h = commit(h, setText(h.present, "c00", "A"));
    h = commit(h, setText(h.present, "c00", "B"));
    expect(h.present.cells[0].text).toBe("B");
    h = undo(h);
    expect(h.present.cells[0].text).toBe("A");
    h = redo(h);
    expect(h.present.cells[0].text).toBe("B");
    h = undo(undo(h));
    expect(h.present.cells[0].text).toBe("Item");
    expect(undo(h)).toBe(h);
    h = commit(h, setText(h.present, "c00", "C"));
    expect(h.future).toHaveLength(0);
    expect(redo(h)).toBe(h);
    expect(commit(h, null)).toBe(h); // failed op does not enter history
  });

  it("caps history length", () => {
    let h = startHistory(grid());
    for (let i = 0; i < 150; i++) h = commit(h, setText(h.present, "c00", String(i)));
    expect(h.past.length).toBe(100);
  });
});

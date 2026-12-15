"""Turn Table Transformer structure elements into a rows x columns grid with spans and headers."""

from __future__ import annotations

from ml.geometry import BBox, nms
from ml.types import Cell, ExtractedTable, StructureElement

ROW, COL = "table row", "table column"
COL_HEADER, ROW_HEADER, SPAN = (
    "table column header",
    "table projected row header",
    "table spanning cell",
)


def _dedupe(elements: list[StructureElement], iou: float = 0.5) -> list[StructureElement]:
    keep = nms([e.bbox for e in elements], [e.score for e in elements], iou)
    return [elements[i] for i in keep]


def _boundaries(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Make sorted 1-D intervals contiguous: shared edges at the midpoint of each gap/overlap."""
    out = [list(iv) for iv in intervals]
    for i in range(len(out) - 1):
        mid = (out[i][1] + out[i + 1][0]) / 2
        out[i][1] = out[i + 1][0] = mid
    return [(a, b) for a, b in out]


def build_grid(
    elements: list[StructureElement],
    table_bbox: BBox,
    page_index: int,
    detection_score: float,
    min_span_cover: float = 0.5,
) -> ExtractedTable:
    rows = sorted(_dedupe([e for e in elements if e.label == ROW]), key=lambda e: e.bbox.center[1])
    cols = sorted(_dedupe([e for e in elements if e.label == COL]), key=lambda e: e.bbox.center[0])
    warnings: list[str] = []
    if not rows or not cols:
        return ExtractedTable(
            page_index, table_bbox, detection_score, 0, 0, [], 0, 0.0,
            ["Structure model found no rows or no columns; table needs manual review."],
        )  # fmt: skip

    ys = _boundaries([(r.bbox.y0, r.bbox.y1) for r in rows])
    xs = _boundaries([(c.bbox.x0, c.bbox.x1) for c in cols])
    n_rows, n_cols = len(rows), len(cols)
    x_lo, x_hi, y_lo, y_hi = xs[0][0], xs[-1][1], ys[0][0], ys[-1][1]

    def cell_box(r0: int, r1: int, c0: int, c1: int) -> BBox:
        return BBox(xs[c0][0], ys[r0][0], xs[c1][1], ys[r1][1])

    # Header rows: leading rows that are mostly covered by a predicted column-header region.
    header_rows = 0
    hdrs = [e for e in elements if e.label == COL_HEADER]
    for i in range(n_rows):
        row_box = BBox(x_lo, ys[i][0], x_hi, ys[i][1])
        if row_box.area > 0 and any(row_box.overlap_fraction(h.bbox) >= 0.5 for h in hdrs):
            header_rows = i + 1
        else:
            break
    if header_rows == 0:
        warnings.append("No column header predicted; header row was not assumed.")

    # Spans: claim grid positions for each spanning cell, highest score first, no overlaps.
    owner: dict[tuple[int, int], int] = {}
    spans: list[tuple[int, int, int, int, bool]] = []  # r0, r1, c0, c1, row_header

    def claim(r0: int, r1: int, c0: int, c1: int, row_header: bool) -> bool:
        pos = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        if any(p in owner for p in pos):
            return False
        for p in pos:
            owner[p] = len(spans)
        spans.append((r0, r1, c0, c1, row_header))
        return True

    for s in sorted((e for e in elements if e.label == SPAN), key=lambda e: -e.score):
        covered = [
            (r, c)
            for r in range(n_rows)
            for c in range(n_cols)
            if cell_box(r, r, c, c).area > 0
            and cell_box(r, r, c, c).overlap_fraction(s.bbox) >= min_span_cover
        ]
        if len(covered) < 2:
            continue
        r0, r1 = min(r for r, _ in covered), max(r for r, _ in covered)
        c0, c1 = min(c for _, c in covered), max(c for _, c in covered)
        if not claim(r0, r1, c0, c1, False):
            warnings.append(f"Dropped overlapping spanning cell at rows {r0}-{r1}, cols {c0}-{c1}.")

    # Projected row headers (section rows): span the full row if nothing else claimed it.
    for e in elements:
        if e.label != ROW_HEADER:
            continue
        for i in range(n_rows):
            row_box = BBox(x_lo, ys[i][0], x_hi, ys[i][1])
            if row_box.area > 0 and row_box.overlap_fraction(e.bbox) >= 0.5 and n_cols > 1:
                claim(i, i, 0, n_cols - 1, True)

    cells: list[Cell] = []
    for r0, r1, c0, c1, row_header in spans:
        cells.append(Cell(r0, c0, r1 - r0 + 1, c1 - c0 + 1, cell_box(r0, r1, c0, c1),
                          is_header=r0 < header_rows, is_row_header=row_header))  # fmt: skip
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) not in owner:
                cells.append(Cell(r, c, 1, 1, cell_box(r, r, c, c), is_header=r < header_rows))
    cells.sort(key=lambda c: (c.row, c.col))
    scores = [e.score for e in rows + cols]
    return ExtractedTable(
        page_index, BBox(x_lo, y_lo, x_hi, y_hi), detection_score, n_rows, n_cols, cells,
        header_rows, sum(scores) / len(scores), warnings,
    )  # fmt: skip

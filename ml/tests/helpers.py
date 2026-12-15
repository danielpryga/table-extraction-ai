"""Test helpers."""

from __future__ import annotations

from ml.geometry import BBox
from ml.types import Cell, ExtractedTable


def make_table(
    rows: list[list[str]], header_rows: int = 1, spans: dict | None = None
) -> ExtractedTable:
    """Build a tiny ExtractedTable on a 100x30 px cell lattice for unit tests."""
    spans = spans or {}
    n_rows, n_cols = len(rows), len(rows[0])
    covered = set()
    for (r, c), (rs, cs) in spans.items():
        covered |= {(rr, cc) for rr in range(r, r + rs) for cc in range(c, c + cs)} - {(r, c)}
    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in covered:
                continue
            rs, cs = spans.get((r, c), (1, 1))
            cells.append(
                Cell(
                    r,
                    c,
                    rs,
                    cs,
                    BBox(c * 100, r * 30, (c + cs) * 100, (r + rs) * 30),
                    text=rows[r][c],
                    confidence=0.95,
                    is_header=r < header_rows,
                )
            )
    return ExtractedTable(
        0, BBox(0, 0, n_cols * 100, n_rows * 30), 0.99, n_rows, n_cols, cells, header_rows
    )


class GTDetector:
    """Returns the ground-truth table boxes: isolates everything *except* detection."""

    def __init__(self, doc):
        self.boxes = [BBox.from_any(t.bbox) for t in doc.tables]

    def detect(self, image):
        from ml.types import Detection

        return [Detection(b, 0.99) for b in self.boxes]


class GTRecognizer:
    """Returns ground-truth rows/columns/spans/headers as if a perfect structure model predicted them."""

    def __init__(self, doc):
        self.gt = doc.tables

    def recognize(self, image, table_bbox):
        from ml.types import StructureElement

        t = next(t for t in self.gt if BBox.from_any(t.bbox).iou(table_bbox) > 0.9)
        els = [StructureElement("table row", BBox.from_any(b), 0.99) for b in t.row_boxes]
        els += [StructureElement("table column", BBox.from_any(b), 0.99) for b in t.col_boxes]
        els += [
            StructureElement("table spanning cell", BBox.from_any(c.bbox), 0.99)
            for c in t.cells
            if c.row_span > 1 or c.col_span > 1
        ]
        hdr = [t.bbox[0], t.row_boxes[0][1], t.bbox[2], t.row_boxes[t.header_rows - 1][3]]
        els.append(StructureElement("table column header", BBox.from_any(hdr), 0.99))
        return els

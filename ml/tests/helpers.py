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


from ml.evaluation.oracle import GTDetector, GTRecognizer  # noqa: E402, F401  (re-exported for tests)

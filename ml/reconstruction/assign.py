"""Coordinate-based assignment of OCR / native words to reconstructed cells."""

from __future__ import annotations

from statistics import median

from ml.types import Cell, ExtractedTable, Word


def order_words(words: list[Word]) -> list[Word]:
    """Reading order: group into lines by vertical centre, then left-to-right."""
    if not words:
        return []
    h = median(w.bbox.height for w in words) or 1.0
    ws = sorted(words, key=lambda w: w.bbox.center[1])
    lines: list[list[Word]] = [[ws[0]]]
    for w in ws[1:]:
        ref = sum(x.bbox.center[1] for x in lines[-1]) / len(lines[-1])
        if abs(w.bbox.center[1] - ref) <= 0.6 * h:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [w for line in lines for w in sorted(line, key=lambda w: w.bbox.x0)]


def assign_words(
    table: ExtractedTable,
    words: list[Word],
    min_confidence: float = 0.6,
    min_cover: float = 0.3,
    ambiguity_margin: float = 0.35,
) -> None:
    """Fill ``text``, ``confidence``, ``word_count`` and review flags in place.

    A word goes to the cell covering most of its area. A word whose second-best cell also
    covers >= ``ambiguity_margin`` of it straddles a boundary: it is still assigned to the best
    cell, but both cells are flagged. Words outside the table are ignored.
    """
    members: dict[int, list[Word]] = {i: [] for i in range(len(table.cells))}
    for w in words:
        if w.bbox.area <= 0 or not w.text.strip():
            continue
        scored = sorted(
            ((w.bbox.overlap_fraction(c.bbox), i) for i, c in enumerate(table.cells)), reverse=True
        )
        best, bi = scored[0]
        if best < min_cover:
            continue
        members[bi].append(w)
        if len(scored) > 1 and scored[1][0] >= ambiguity_margin:
            for idx in (bi, scored[1][1]):
                _flag(table.cells[idx], "word straddles cell boundary")
    for i, cell in enumerate(table.cells):
        ws = order_words(members[i])
        cell.word_count = len(ws)
        cell.text = " ".join(w.text for w in ws)
        cell.confidence = sum(w.confidence for w in ws) / len(ws) if ws else 0.0
        if ws and cell.confidence < min_confidence:
            _flag(cell, f"low OCR confidence ({cell.confidence:.2f})")


def _flag(c: Cell, reason: str) -> None:
    c.needs_review = True
    if reason not in c.review_reasons:
        c.review_reasons.append(reason)

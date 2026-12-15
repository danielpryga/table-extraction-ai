"""Table editing: validated full-grid replacement and single-cell patches, with an audit trail."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db import models as m
from app.schemas import CellIn, CellPatch, TableUpdate


class TableEditError(ValueError):
    """The submitted grid is structurally invalid (overlaps, gaps, out of bounds)."""


class VersionConflictError(Exception):
    pass


def validate_grid(n_rows: int, n_cols: int, cells: list[CellIn]) -> None:
    covered: set[tuple[int, int]] = set()
    for c in cells:
        if c.row + c.row_span > n_rows or c.col + c.col_span > n_cols:
            raise TableEditError(f"Cell ({c.row},{c.col}) spans outside the {n_rows}x{n_cols} grid")
        for r in range(c.row, c.row + c.row_span):
            for k in range(c.col, c.col + c.col_span):
                if (r, k) in covered:
                    raise TableEditError(
                        f"Grid position ({r},{k}) is covered by more than one cell"
                    )
                covered.add((r, k))
    if len(covered) != n_rows * n_cols:
        missing = next(
            (r, k) for r in range(n_rows) for k in range(n_cols) if (r, k) not in covered
        )
        raise TableEditError(f"Grid position {missing} is not covered by any cell")


def _approx_bbox(table: m.DetectedTable, c: CellIn) -> list[float]:
    x0, y0, x1, y1 = table.bbox
    cw, rh = (
        (x1 - x0) / table.n_cols if table.n_cols else 0,
        (y1 - y0) / table.n_rows if table.n_rows else 0,
    )
    return [
        x0 + c.col * cw,
        y0 + c.row * rh,
        x0 + (c.col + c.col_span) * cw,
        y0 + (c.row + c.row_span) * rh,
    ]


def _types(
    table_rows: list[m.TableCell], n_rows: int, n_cols: int, header_rows: int, language: str | None
):
    """Recompute per-cell data types and column types for edited text (no review flags)."""
    from ml.geometry import BBox
    from ml.reconstruction import annotate_types
    from ml.types import Cell, ExtractedTable

    cells = [
        Cell(c.row, c.col, c.row_span, c.col_span, BBox(0, 0, 1, 1), text=c.text,
             is_header=c.row < header_rows, is_row_header=c.is_row_header)
        for c in table_rows
    ]  # fmt: skip
    t = ExtractedTable(0, BBox(0, 0, 1, 1), 1.0, n_rows, n_cols, cells, header_rows)
    col_types = annotate_types(t, language)
    return {(c.row, c.col): c.data_type.value for c in cells}, [x.value for x in col_types]


def replace_table(
    session: Session, table: m.DetectedTable, payload: TableUpdate, language: str | None = None
) -> m.DetectedTable:
    if payload.expected_version is not None and payload.expected_version != table.version:
        raise VersionConflictError(f"Table was modified (server version {table.version})")
    validate_grid(payload.n_rows, payload.n_cols, payload.cells)
    old = {c.id: c for c in table.cells}
    changes: list[dict] = []
    keep: set[str] = set()
    new_cells: list[m.TableCell] = []
    for ci in payload.cells:
        prev = old.get(ci.id) if ci.id else None
        if prev is not None and prev.id not in keep:
            keep.add(prev.id)
            changed_text = prev.text != ci.text
            if changed_text:
                changes.append(
                    {"row": ci.row, "col": ci.col, "before": prev.text, "after": ci.text}
                )
            prev.row, prev.col, prev.row_span, prev.col_span = (
                ci.row,
                ci.col,
                ci.row_span,
                ci.col_span,
            )
            prev.text, prev.is_header, prev.is_row_header = (
                ci.text,
                ci.row < payload.header_rows,
                ci.is_row_header,
            )
            if ci.bbox:
                prev.bbox = ci.bbox
            if changed_text:  # a human looked at it: clear machine flags
                prev.needs_review, prev.review_reasons = False, []
            new_cells.append(prev)
        else:
            if ci.text:
                changes.append({"row": ci.row, "col": ci.col, "before": None, "after": ci.text})
            new_cells.append(m.TableCell(
                table_id=table.id, row=ci.row, col=ci.col, row_span=ci.row_span, col_span=ci.col_span,
                bbox=ci.bbox or _approx_bbox(table, ci), text=ci.text, original_text="", confidence=0.0,
                is_header=ci.row < payload.header_rows, is_row_header=ci.is_row_header, needs_review=False,
            ))  # fmt: skip
    for cid, cell in old.items():
        if cid not in keep:
            changes.append(
                {
                    "row": cell.row,
                    "col": cell.col,
                    "before": cell.text,
                    "after": None,
                    "removed": True,
                }
            )
            session.delete(cell)
    structure_changed = (table.n_rows, table.n_cols, table.header_rows) != (
        payload.n_rows,
        payload.n_cols,
        payload.header_rows,
    )
    type_map, col_types = _types(
        new_cells, payload.n_rows, payload.n_cols, payload.header_rows, language
    )
    for c in new_cells:
        c.data_type = type_map[(c.row, c.col)]
        if c not in table.cells:
            session.add(c)
    prev_shape = [table.n_rows, table.n_cols, table.header_rows]
    table.n_rows, table.n_cols, table.header_rows = (
        payload.n_rows,
        payload.n_cols,
        payload.header_rows,
    )
    table.column_types, table.corrected, table.version = col_types, True, table.version + 1
    if changes or structure_changed:
        session.add(m.UserCorrection(
            table_id=table.id, action="structure_edit" if structure_changed else "cell_edit",
            detail={"shape_before": prev_shape, "shape_after": [payload.n_rows, payload.n_cols, payload.header_rows],
                    "changes": changes[:500], "n_changes": len(changes)},
        ))  # fmt: skip
    session.commit()
    session.refresh(table)
    return table


def patch_cell(
    session: Session,
    table: m.DetectedTable,
    cell: m.TableCell,
    patch: CellPatch,
    language: str | None = None,
) -> m.TableCell:
    detail: dict = {"row": cell.row, "col": cell.col}
    if patch.text is not None and patch.text != cell.text:
        detail.update(before=cell.text, after=patch.text)
        cell.text = patch.text
        cell.needs_review, cell.review_reasons = False, []
    if patch.is_header is not None:
        cell.is_header = patch.is_header
    if patch.needs_review is not None:
        cell.needs_review = patch.needs_review
        if not patch.needs_review:
            cell.review_reasons = []
    type_map, col_types = _types(
        list(table.cells), table.n_rows, table.n_cols, table.header_rows, language
    )
    for c in table.cells:
        c.data_type = type_map[(c.row, c.col)]
    table.column_types, table.corrected, table.version = col_types, True, table.version + 1
    session.add(m.UserCorrection(table_id=table.id, action="cell_edit", detail=detail))
    session.commit()
    session.refresh(cell)
    return cell

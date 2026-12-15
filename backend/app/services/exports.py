"""Build exports from stored (possibly user-corrected) tables."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.security import safe_filename
from app.db import models as m
from app.services.storage import Storage


def to_ml_table(t: m.DetectedTable):
    from ml.geometry import BBox
    from ml.types import Cell, DataType, ExtractedTable

    cells = [
        Cell(
            c.row, c.col, c.row_span, c.col_span, BBox.from_any(c.bbox), text=c.text, confidence=c.confidence,
            is_header=c.row < t.header_rows, is_row_header=c.is_row_header, data_type=DataType(c.data_type),
            needs_review=c.needs_review, review_reasons=list(c.review_reasons),
        )
        for c in t.cells
    ]  # fmt: skip
    return ExtractedTable(
        t.page_index, BBox.from_any(t.bbox), t.detection_score, t.n_rows, t.n_cols, cells, t.header_rows,
        t.structure_score, list(t.warnings), [DataType(x) for x in t.column_types],
    )  # fmt: skip


def create_export(
    session: Session,
    storage: Storage,
    doc: m.Document,
    tables: list[m.DetectedTable],
    fmt: str,
    language: str | None,
):
    from ml.export import export_tables

    payload, media_type, ext = export_tables([to_ml_table(t) for t in tables], fmt, language)
    stem = safe_filename(doc.filename).rsplit(".", 1)[0] or "tables"
    filename = f"{stem}.{ext}"
    stored = storage.save_export(payload, ext)
    rec = m.ExportRecord(document_id=doc.id, table_ids=[t.id for t in tables], format=fmt,
                         filename=stored, size_bytes=len(payload))  # fmt: skip
    session.add(rec)
    session.commit()
    return rec, payload, media_type, filename

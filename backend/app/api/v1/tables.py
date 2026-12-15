from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import DB, document_or_404, table_or_404
from app.core.errors import AppError
from app.db import models as m
from app.repositories import DocumentRepository, TableRepository
from app.schemas import CellOut, CellPatch, TableOut, TableSummary, TableUpdate
from app.services.tables import TableEditError, VersionConflictError, patch_cell, replace_table

router = APIRouter(tags=["tables"])


def _summary(t: m.DetectedTable) -> TableSummary:
    s = TableSummary.model_validate(t)
    s.review_count = sum(1 for c in t.cells if c.needs_review)
    return s


def _full(t: m.DetectedTable) -> TableOut:
    return TableOut(**_summary(t).model_dump(), cells=[CellOut.model_validate(c) for c in t.cells])


def _language(t: m.DetectedTable, db) -> str | None:
    job = db.get(m.ProcessingJob, t.job_id)
    langs = (job.config or {}).get("languages") if job else None
    return langs[0] if langs else None


@router.get(
    "/documents/{doc_id}/tables",
    response_model=list[TableSummary],
    summary="Tables of the latest successful job",
)
def document_tables(doc_id: str, db: DB):
    document_or_404(db, doc_id)
    job = DocumentRepository(db).latest_job(doc_id)
    return [_summary(t) for t in TableRepository(db).for_job(job.id)] if job else []


@router.get("/tables/{table_id}", response_model=TableOut)
def get_table(table_id: str, db: DB):
    return _full(table_or_404(db, table_id))


@router.put(
    "/tables/{table_id}", response_model=TableOut, summary="Replace the table grid (editor save)"
)
def update_table(table_id: str, payload: TableUpdate, db: DB):
    t = table_or_404(db, table_id)
    try:
        replace_table(db, t, payload, _language(t, db))
    except TableEditError as exc:
        db.rollback()
        raise AppError(422, "invalid_table", str(exc)) from exc
    except VersionConflictError as exc:
        db.rollback()
        raise AppError(409, "version_conflict", str(exc)) from exc
    return _full(table_or_404(db, table_id))


@router.patch("/tables/{table_id}/cells/{cell_id}", response_model=CellOut, summary="Edit one cell")
def edit_cell(table_id: str, cell_id: str, patch: CellPatch, db: DB):
    t = table_or_404(db, table_id)
    cell = next((c for c in t.cells if c.id == cell_id), None)
    if cell is None:
        raise AppError(404, "cell_not_found", "Cell not found")
    return CellOut.model_validate(patch_cell(db, t, cell, patch, _language(t, db)))


@router.get(
    "/tables/{table_id}/corrections",
    response_model=list[dict],
    summary="Audit trail of user corrections",
)
def corrections(table_id: str, db: DB):
    table_or_404(db, table_id)
    return [{"id": c.id, "action": c.action, "detail": c.detail, "created_at": c.created_at.isoformat()}
            for c in TableRepository(db).corrections(table_id)]  # fmt: skip

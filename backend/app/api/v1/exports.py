from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy import select

from app.api.deps import DB, StorageDep, document_or_404
from app.core.errors import AppError
from app.db import models as m
from app.repositories import DocumentRepository, TableRepository
from app.schemas import ExportOut, ExportRequest
from app.services.exports import create_export

router = APIRouter(tags=["exports"])
_DISPOSITION = "attachment; filename*=UTF-8''{}"


@router.post("/documents/{doc_id}/exports", summary="Generate and download an export")
def export_document(doc_id: str, req: ExportRequest, db: DB, storage: StorageDep):
    doc = document_or_404(db, doc_id)
    tables = TableRepository(db)
    if req.table_ids:
        selected = tables.by_ids(doc_id, req.table_ids)
        if len(selected) != len(set(req.table_ids)):
            raise AppError(
                404, "table_not_found", "One or more tables do not belong to this document"
            )
    else:
        job = DocumentRepository(db).latest_job(doc_id)
        selected = tables.for_job(job.id) if job else []
    if not selected:
        raise AppError(422, "nothing_to_export", "The document has no extracted tables")
    try:
        _, payload, media_type, filename = create_export(
            db, storage, doc, selected, req.format, req.language
        )
    except ValueError as exc:
        raise AppError(422, "export_not_supported", str(exc)) from exc
    return Response(payload, media_type=media_type, headers={
        "Content-Disposition": _DISPOSITION.format(quote(filename)), "X-Content-Type-Options": "nosniff"})  # fmt: skip


@router.get("/exports", response_model=dict, summary="Export history")
def list_exports(
    db: DB,
    document_id: str | None = None,
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    stmt = select(m.ExportRecord)
    if document_id:
        stmt = stmt.where(m.ExportRecord.document_id == document_id)
    rows = db.scalars(
        stmt.order_by(m.ExportRecord.created_at.desc()).limit(limit).offset(offset)
    ).all()
    return {"items": [ExportOut.model_validate(r).model_dump(mode="json") for r in rows]}


@router.get("/exports/{export_id}/download")
def download_export(export_id: str, db: DB, storage: StorageDep):
    rec = db.get(m.ExportRecord, export_id)
    if rec is None:
        raise AppError(404, "export_not_found", "Export not found")
    path = storage.root / "exports" / rec.filename
    if not path.exists():
        raise AppError(404, "file_missing", "Export file is no longer available")
    doc = db.get(m.Document, rec.document_id)
    stem = (doc.filename.rsplit(".", 1)[0] if doc else "export") or "export"
    return FileResponse(
        path, filename=f"{stem}.{rec.format}", headers={"X-Content-Type-Options": "nosniff"}
    )

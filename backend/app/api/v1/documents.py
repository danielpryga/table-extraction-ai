from __future__ import annotations

import hashlib
import json
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import select

from app.api.deps import DB, StorageDep, document_or_404
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.security import safe_filename
from app.db import models as m
from app.repositories import DocumentRepository
from app.schemas import (
    DocumentDetail,
    DocumentOut,
    JobOut,
    PageOut,
    ProcessingOptions,
    UploadResponse,
    WordOut,
    parse_page_ranges,
)
from app.services.dispatch import submit_job

router = APIRouter(prefix="/documents", tags=["documents"])
_EXT = {"application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tif"}


@router.post(
    "",
    response_model=UploadResponse,
    status_code=201,
    summary="Upload a document and start processing",
)
async def upload_document(
    request: Request,
    db: DB,
    storage: StorageDep,
    file: Annotated[UploadFile, File(description="PDF, PNG, JPEG or TIFF")],
    options: Annotated[str | None, Form(description="JSON-encoded ProcessingOptions")] = None,
):
    from ml.documents import DocumentError, DocumentLimits, UnsupportedDocumentError, load_document

    s = get_settings()
    try:
        opts = (
            ProcessingOptions(**json.loads(options))
            if options
            else ProcessingOptions(
                ocr_engine=s.default_ocr_engine,
                languages=s.default_languages,
                dpi=s.render_dpi,
                detection_threshold=s.detection_threshold,
                structure_threshold=s.structure_threshold,
            )
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise AppError(422, "invalid_options", f"Invalid processing options: {exc}") from exc

    # Stream with a hard cap so an oversized body is rejected without being held in memory.
    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > s.max_upload_bytes:
            raise AppError(413, "file_too_large", f"File exceeds the {s.max_upload_mb} MB limit")
        chunks.append(chunk)
    data = b"".join(chunks)
    try:
        doc_info = load_document(
            data, DocumentLimits(s.max_upload_bytes, s.max_pages, s.max_image_pixels)
        )
    except UnsupportedDocumentError as exc:
        raise AppError(415, "unsupported_media_type", str(exc)) from exc
    except DocumentError as exc:
        raise AppError(422, "invalid_document", str(exc)) from exc
    try:
        parse_page_ranges(opts.pages, doc_info.n_pages)  # validate against the real page count
    except ValueError as exc:
        doc_info.close()
        raise AppError(422, "invalid_options", str(exc)) from exc
    doc = m.Document(
        filename=safe_filename(file.filename), stored_name=storage.save_upload(data, _EXT[doc_info.mime]),
        mime=doc_info.mime, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
        kind=doc_info.kind.value, n_pages=doc_info.n_pages,
    )  # fmt: skip
    doc_info.close()
    job = m.ProcessingJob(document=doc, config=opts.model_dump(), message="Queued")
    db.add_all([doc, job])
    db.commit()
    submit_job(job.id)
    db.refresh(job)
    return UploadResponse(document=DocumentOut.model_validate(doc), job=JobOut.model_validate(job))


@router.get("", response_model=dict, summary="List documents")
def list_documents(
    db: DB, q: str | None = None, limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0)
):
    rows, total = DocumentRepository(db).list(q, limit, offset)
    return {
        "items": [DocumentOut.model_validate(r).model_dump(mode="json") for r in rows],
        "total": total,
    }


@router.get("/{doc_id}", response_model=DocumentDetail)
def get_document(doc_id: str, db: DB):
    doc = DocumentRepository(db).with_detail(doc_id)
    if doc is None:
        raise AppError(404, "document_not_found", "Document not found")
    repo = DocumentRepository(db)
    latest = repo.latest_job(doc_id)
    pages = [p for p in doc.pages if latest and p.job_id == latest.id]
    return DocumentDetail(
        **DocumentOut.model_validate(doc).model_dump(),
        pages=[PageOut.model_validate(p) for p in pages],
        jobs=[JobOut.model_validate(j) for j in sorted(doc.jobs, key=lambda j: j.created_at, reverse=True)],
    )  # fmt: skip


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: str, db: DB, storage: StorageDep):
    doc = document_or_404(db, doc_id)
    if any(j.status in ("queued", "running") for j in doc.jobs):
        raise AppError(409, "job_active", "Cancel active jobs before deleting the document")
    names = DocumentRepository(db).page_names(doc_id)
    stored = doc.stored_name
    db.delete(doc)
    db.commit()
    storage.delete_document_files(stored, names)
    return Response(status_code=204)


@router.get("/{doc_id}/file", summary="Download the original, unmodified upload")
def download_original(doc_id: str, db: DB, storage: StorageDep):
    doc = document_or_404(db, doc_id)
    path = storage.upload_path(doc.stored_name)
    if not path.exists():
        raise AppError(404, "file_missing", "Original file is no longer available")
    return FileResponse(
        path,
        media_type=doc.mime,
        filename=doc.filename,
        headers={"X-Content-Type-Options": "nosniff"},
    )


def _page(db, doc_id: str, page_index: int, job_id: str | None) -> m.DocumentPage:
    document_or_404(db, doc_id)
    if job_id is None:
        job = DocumentRepository(db).latest_job(doc_id)
        if job is None:
            raise AppError(404, "not_processed", "Document has no completed processing job")
        job_id = job.id
    page = db.scalar(select(m.DocumentPage).where(m.DocumentPage.job_id == job_id, m.DocumentPage.page_index == page_index,
                                                   m.DocumentPage.document_id == doc_id))  # fmt: skip
    if page is None:
        raise AppError(404, "page_not_found", "Page not found")
    return page


@router.get(
    "/{doc_id}/pages/{page_index}/image",
    summary="Working image of a page (PNG), the coordinate space of all boxes",
)
def page_image(
    doc_id: str, page_index: int, db: DB, storage: StorageDep, job_id: str | None = None
):
    page = _page(db, doc_id, page_index, job_id)
    return FileResponse(storage.page_image_path(page.image_name), media_type="image/png",
                        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})  # fmt: skip


@router.get(
    "/{doc_id}/pages/{page_index}/words",
    response_model=list[WordOut],
    summary="OCR / native words with confidences",
)
def page_words(doc_id: str, page_index: int, db: DB, job_id: str | None = None):
    page = _page(db, doc_id, page_index, job_id)
    rows = db.scalars(select(m.OcrResult).where(m.OcrResult.page_id == page.id)).all()
    return [
        WordOut(text=r.text, bbox=r.bbox, confidence=r.confidence, source=r.source) for r in rows
    ]

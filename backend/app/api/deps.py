from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.db import models as m
from app.db.session import get_db
from app.repositories import DocumentRepository, JobRepository, TableRepository
from app.services.storage import Storage

DB = Annotated[Session, Depends(get_db)]


@lru_cache
def _storage() -> Storage:
    return Storage()


def get_storage() -> Storage:
    return _storage()


StorageDep = Annotated[Storage, Depends(get_storage)]


def document_or_404(db: Session, doc_id: str) -> m.Document:
    doc = DocumentRepository(db).get(doc_id)
    if doc is None:
        raise AppError(404, "document_not_found", "Document not found")
    return doc


def job_or_404(db: Session, job_id: str) -> m.ProcessingJob:
    job = JobRepository(db).get(job_id)
    if job is None:
        raise AppError(404, "job_not_found", "Job not found")
    return job


def table_or_404(db: Session, table_id: str) -> m.DetectedTable:
    t = TableRepository(db).get(table_id)
    if t is None:
        raise AppError(404, "table_not_found", "Table not found")
    return t

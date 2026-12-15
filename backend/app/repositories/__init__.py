"""Data-access layer: all SQL lives here so routes and services stay query-free."""

from __future__ import annotations

import builtins
from typing import ClassVar

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.db import models as m


class DocumentRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def get(self, doc_id: str) -> m.Document | None:
        return self.s.get(m.Document, doc_id)

    def list(self, q: str | None, limit: int, offset: int) -> tuple[builtins.list[m.Document], int]:
        stmt = select(m.Document)
        if q:
            stmt = stmt.where(m.Document.filename.ilike(f"%{q.replace('%', '').replace('_', '')}%"))
        total = self.s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        rows = self.s.scalars(
            stmt.order_by(m.Document.created_at.desc()).limit(limit).offset(offset)
        ).all()
        return list(rows), total

    def with_detail(self, doc_id: str) -> m.Document | None:
        return self.s.scalar(
            select(m.Document).where(m.Document.id == doc_id)
            .options(selectinload(m.Document.jobs), selectinload(m.Document.pages))
        )  # fmt: skip

    def latest_job(self, doc_id: str, status: str | None = "succeeded") -> m.ProcessingJob | None:
        stmt = select(m.ProcessingJob).where(m.ProcessingJob.document_id == doc_id)
        if status:
            stmt = stmt.where(m.ProcessingJob.status == status)
        return self.s.scalar(stmt.order_by(m.ProcessingJob.created_at.desc()).limit(1))

    def page_names(self, doc_id: str) -> builtins.list[str]:
        return list(
            self.s.scalars(
                select(m.DocumentPage.image_name).where(m.DocumentPage.document_id == doc_id)
            )
        )


class JobRepository:
    SORTS: ClassVar[dict] = {"created_at": m.ProcessingJob.created_at, "duration_s": m.ProcessingJob.duration_s,
             "status": m.ProcessingJob.status, "progress": m.ProcessingJob.progress}  # fmt: skip

    def __init__(self, s: Session) -> None:
        self.s = s

    def get(self, job_id: str) -> m.ProcessingJob | None:
        return self.s.get(m.ProcessingJob, job_id)

    def list(
        self, *, status: str | None, q: str | None, sort: str, desc: bool, limit: int, offset: int
    ):
        stmt = select(m.ProcessingJob, m.Document.filename).join(m.Document)
        if status:
            stmt = stmt.where(m.ProcessingJob.status.in_(status.split(",")))
        if q:
            stmt = stmt.where(
                or_(m.Document.filename.ilike(f"%{q}%"), m.ProcessingJob.id.like(f"{q}%"))
            )
        total = self.s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        col = self.SORTS.get(sort, m.ProcessingJob.created_at)
        stmt = stmt.order_by(col.desc() if desc else col.asc()).limit(limit).offset(offset)
        rows = self.s.execute(stmt).all()
        counts = dict(self.s.execute(
            select(m.DetectedTable.job_id, func.count()).where(m.DetectedTable.job_id.in_([j.id for j, _ in rows]))
            .group_by(m.DetectedTable.job_id)).all()) if rows else {}  # fmt: skip
        return [(j, fn, counts.get(j.id, 0)) for j, fn in rows], total

    def metrics(self, job_id: str) -> builtins.list[m.ProcessingMetric]:
        return list(
            self.s.scalars(select(m.ProcessingMetric).where(m.ProcessingMetric.job_id == job_id))
        )


class TableRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def get(self, table_id: str) -> m.DetectedTable | None:
        return self.s.scalar(
            select(m.DetectedTable)
            .where(m.DetectedTable.id == table_id)
            .options(selectinload(m.DetectedTable.cells))
        )

    def for_job(self, job_id: str) -> list[m.DetectedTable]:
        return list(self.s.scalars(
            select(m.DetectedTable).where(m.DetectedTable.job_id == job_id)
            .options(selectinload(m.DetectedTable.cells)).order_by(m.DetectedTable.page_index, m.DetectedTable.id)))  # fmt: skip

    def by_ids(self, doc_id: str, ids: list[str]) -> list[m.DetectedTable]:
        return list(self.s.scalars(
            select(m.DetectedTable).where(m.DetectedTable.document_id == doc_id, m.DetectedTable.id.in_(ids))
            .options(selectinload(m.DetectedTable.cells)).order_by(m.DetectedTable.page_index)))  # fmt: skip

    def corrections(self, table_id: str) -> list[m.UserCorrection]:
        return list(self.s.scalars(
            select(m.UserCorrection).where(m.UserCorrection.table_id == table_id).order_by(m.UserCorrection.created_at.desc())))  # fmt: skip

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Query

from app.api.deps import DB, job_or_404
from app.core.errors import AppError
from app.db import models as m
from app.repositories import JobRepository
from app.schemas import JobOut, ProcessingOptions
from app.services.dispatch import submit_job

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _out(job: m.ProcessingJob, filename: str | None = None, n_tables: int | None = None) -> JobOut:
    out = JobOut.model_validate(job)
    out.filename, out.n_tables = filename, n_tables
    return out


@router.get("", response_model=dict, summary="List processing jobs (history)")
def list_jobs(
    db: DB,
    status: str | None = Query(
        None, description="Comma-separated: queued,running,succeeded,failed,cancelled"
    ),
    q: str | None = Query(None, max_length=100),
    sort: Literal["created_at", "duration_s", "status", "progress"] = "created_at",
    desc: bool = True,
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    rows, total = JobRepository(db).list(
        status=status, q=q, sort=sort, desc=desc, limit=limit, offset=offset
    )
    return {"items": [_out(j, fn, n).model_dump(mode="json") for j, fn, n in rows], "total": total}


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: DB):
    job = job_or_404(db, job_id)
    return _out(job, job.document.filename)


@router.get("/{job_id}/metrics", response_model=dict[str, float])
def job_metrics(job_id: str, db: DB):
    job_or_404(db, job_id)
    return {mt.name: mt.value for mt in JobRepository(db).metrics(job_id)}


@router.post("/{job_id}/cancel", response_model=JobOut, summary="Request cancellation")
def cancel_job(job_id: str, db: DB):
    job = job_or_404(db, job_id)
    if job.status in ("succeeded", "failed", "cancelled"):
        raise AppError(409, "job_finished", f"Job already {job.status}")
    job.cancel_requested = True
    if job.status == "queued":  # not started yet: terminal immediately; the worker will skip it
        job.status, job.message, job.finished_at = "cancelled", "Cancelled", datetime.now(UTC)
    else:
        job.message = "Cancelling…"
    db.commit()
    return _out(job, job.document.filename)


@router.post(
    "/{job_id}/reprocess", response_model=JobOut, status_code=201, summary="Run the document again"
)
def reprocess(job_id: str, db: DB, options: Annotated[ProcessingOptions | None, Body()] = None):
    old = job_or_404(db, job_id)
    if old.document.jobs and any(j.status in ("queued", "running") for j in old.document.jobs):
        raise AppError(409, "job_active", "Another job for this document is still active")
    cfg = options.model_dump() if options else dict(old.config)
    job = m.ProcessingJob(
        document_id=old.document_id, config=cfg, reprocess_of=old.id, message="Queued"
    )
    db.add(job)
    db.commit()
    submit_job(job.id)
    db.refresh(job)
    return _out(job, old.document.filename)

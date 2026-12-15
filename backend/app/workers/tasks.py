from __future__ import annotations

from celery.exceptions import SoftTimeLimitExceeded

from app.services.processing import run_job
from app.workers.celery_app import celery_app


@celery_app.task(name="tea.process_job", bind=True)
def process_job(self, job_id: str) -> str:
    """Retries/timeouts of the *pipeline* are handled inside ``run_job`` (so state stays in the DB)."""
    try:
        return run_job(job_id)
    except SoftTimeLimitExceeded:
        from app.db import models as m
        from app.db.session import session_scope

        with session_scope() as s:
            job = s.get(m.ProcessingJob, job_id)
            if job and job.status not in ("succeeded", "cancelled"):
                job.status, job.error_code, job.error = "failed", "timeout", "Processing timed out"
        return "failed"

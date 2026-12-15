"""Submit a job to the configured executor."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from app.core.config import get_settings
from app.services.processing import run_job

log = logging.getLogger(__name__)
_pool: ThreadPoolExecutor | None = None


def _get_pool() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(
            max_workers=get_settings().worker_concurrency, thread_name_prefix="job"
        )
    return _pool


def submit_job(job_id: str) -> None:
    mode = get_settings().job_execution
    if mode == "inline":
        run_job(job_id)
    elif mode == "thread":
        _get_pool().submit(_safe_run, job_id)
    else:
        from app.workers.tasks import process_job

        process_job.delay(job_id)


def _safe_run(job_id: str) -> None:
    try:
        run_job(job_id)
    except Exception:  # pragma: no cover - run_job already records failures
        log.exception("unhandled job error", extra={"job_id": job_id})

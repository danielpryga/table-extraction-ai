"""Execute a processing job and persist its results.

``run_job`` is the single entry point used by every execution mode (Celery task, thread pool,
inline). It is idempotent per attempt: previous results of the same job are replaced.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models as m
from app.db.session import get_sessionmaker
from app.services import pipeline_factory
from app.services.storage import Storage

log = logging.getLogger(__name__)

#: Errors a retry cannot fix; the job fails immediately with a stable code.
PERMANENT_ERRORS = (
    "DocumentError",
    "UnsupportedDocumentError",
    "OCRUnavailableError",
    "ValueError",
)


def _now() -> datetime:
    return datetime.now(UTC)


def error_code_for(exc: BaseException) -> str:
    return {
        "UnsupportedDocumentError": "unsupported_document",
        "DocumentError": "invalid_document",
        "OCRUnavailableError": "ocr_unavailable",
        "ValueError": "invalid_options",
        "TimeoutError": "timeout",
    }.get(type(exc).__name__, "processing_error")


def is_permanent(exc: BaseException) -> bool:
    return any(c.__name__ in PERMANENT_ERRORS for c in type(exc).__mro__)


class JobCancelled(Exception):
    pass


def _set(session: Session, job: m.ProcessingJob, **fields) -> None:
    for k, v in fields.items():
        setattr(job, k, v)
    session.commit()


def run_job(job_id: str, storage: Storage | None = None) -> str:
    """Run one job to a terminal state (retrying transient failures). Returns the final status."""
    storage = storage or Storage()
    settings = get_settings()
    max_attempts = 1 + settings.job_max_retries
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        with get_sessionmaker()() as session:
            job = session.get(m.ProcessingJob, job_id)
            if job is None:
                return "missing"
            if job.cancel_requested or job.status == "cancelled":
                _set(session, job, status="cancelled", message="Cancelled", finished_at=_now())
                return "cancelled"
            _set(session, job, status="running", attempts=attempt, started_at=job.started_at or _now(),
                 error=None, error_code=None, message="Starting")  # fmt: skip
            t0 = time.perf_counter()
            try:
                _execute(session, job, storage)
            except JobCancelled:
                session.rollback()
                _clear_results(session, job, storage)
                _set(session, job, status="cancelled", message="Cancelled", finished_at=_now(),
                     duration_s=time.perf_counter() - t0)  # fmt: skip
                return "cancelled"
            except Exception as exc:
                session.rollback()
                last_exc = exc
                log.warning(
                    "job attempt failed",
                    extra={"job_id": job_id, "attempt": attempt, "error": str(exc)},
                )
                _clear_results(session, job, storage)
                if is_permanent(exc) or attempt == max_attempts:
                    _set(session, job, status="failed", error=str(exc)[:2000], error_code=error_code_for(exc),
                         message="Failed", finished_at=_now(), duration_s=time.perf_counter() - t0)  # fmt: skip
                    return "failed"
                _set(
                    session,
                    job,
                    status="queued",
                    message=f"Retrying after error (attempt {attempt})",
                )
                time.sleep(min(2**attempt, 10) if settings.env != "test" else 0)
                continue
            _set(session, job, status="succeeded", progress=1.0, message="Done", finished_at=_now(),
                 duration_s=time.perf_counter() - t0)  # fmt: skip
            return "succeeded"
    log.error("job exhausted retries", extra={"job_id": job_id, "error": str(last_exc)})
    return "failed"  # pragma: no cover


def _clear_results(session: Session, job: m.ProcessingJob, storage: Storage) -> None:
    pages = session.scalars(select(m.DocumentPage).where(m.DocumentPage.job_id == job.id)).all()
    storage.delete_page_images([p.image_name for p in pages])
    session.execute(delete(m.DetectedTable).where(m.DetectedTable.job_id == job.id))
    session.execute(delete(m.DocumentPage).where(m.DocumentPage.job_id == job.id))
    session.execute(delete(m.ProcessingMetric).where(m.ProcessingMetric.job_id == job.id))
    session.commit()


def _execute(session: Session, job: m.ProcessingJob, storage: Storage) -> None:
    doc = session.get(m.Document, job.document_id)
    assert doc is not None
    _clear_results(session, job, storage)
    pipeline = pipeline_factory.build_pipeline(job.config, doc.n_pages)
    data = storage.read_upload(doc.stored_name)
    last_commit = 0.0

    def should_cancel() -> bool:
        session.refresh(job, attribute_names=["cancel_requested"])
        return bool(job.cancel_requested)

    def progress(frac: float, msg: str) -> None:
        nonlocal last_commit
        if time.monotonic() - last_commit > 0.5 or frac >= 1.0:
            job.progress, job.message = min(frac * 0.95, 0.95), msg
            session.commit()
            last_commit = time.monotonic()

    from ml.pipeline import ProcessingCancelled

    try:
        result = pipeline.process_document(data, progress=progress, should_cancel=should_cancel)
    except ProcessingCancelled as exc:
        raise JobCancelled from exc

    doc.kind, doc.n_pages = result.kind.value, result.n_pages
    job.model_version = pipeline_factory.model_version_label(job.config)
    for pr in result.pages:
        name = storage.save_page_image(doc.id, job.id, pr.page_index, pr.image)
        page = m.DocumentPage(
            document_id=doc.id, job_id=job.id, page_index=pr.page_index, width=pr.width, height=pr.height,
            dpi=pr.dpi, image_name=name, has_text_layer=pr.ocr_engine == "native",
            ocr_engine=pr.ocr_engine, geometry=pr.geometry,
        )  # fmt: skip
        session.add(page)
        session.flush()
        session.add_all(
            m.OcrResult(
                page_id=page.id,
                text=w.text,
                bbox=w.bbox.to_list(),
                confidence=w.confidence,
                source=w.source,
            )
            for w in pr.words
        )
        for t in pr.tables:
            table = m.DetectedTable(
                job_id=job.id, document_id=doc.id, page_index=pr.page_index, bbox=t.bbox.to_list(),
                detection_score=t.detection_score, structure_score=t.structure_score, n_rows=t.n_rows,
                n_cols=t.n_cols, header_rows=t.header_rows, column_types=[c.value for c in t.column_types],
                warnings=t.warnings,
            )  # fmt: skip
            session.add(table)
            session.flush()
            session.add_all(
                m.TableCell(
                    table_id=table.id, row=c.row, col=c.col, row_span=c.row_span, col_span=c.col_span,
                    bbox=c.bbox.to_list(), text=c.text, original_text=c.text, confidence=c.confidence,
                    is_header=c.is_header, is_row_header=c.is_row_header, data_type=c.data_type.value,
                    needs_review=c.needs_review, review_reasons=c.review_reasons,
                )
                for c in t.cells
            )  # fmt: skip
        for k, v in pr.timings.items():
            session.add(m.ProcessingMetric(job_id=job.id, name=f"p{pr.page_index}.{k}", value=v))
    session.add_all([
        m.ProcessingMetric(job_id=job.id, name="peak_rss_mb", value=result.peak_rss_mb),
        m.ProcessingMetric(job_id=job.id, name="total_s", value=result.timings["total_s"]),
    ])  # fmt: skip
    session.commit()

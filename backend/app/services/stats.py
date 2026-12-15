from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.db import models as m


def overview(session: Session, days: int = 14) -> dict:
    n_docs = session.scalar(select(func.count(m.Document.id))) or 0
    n_tables = session.scalar(select(func.count(m.DetectedTable.id))) or 0
    status_counts = dict(
        session.execute(
            select(m.ProcessingJob.status, func.count()).group_by(m.ProcessingJob.status)
        ).all()
    )
    finished = status_counts.get("succeeded", 0) + status_counts.get("failed", 0)
    avg_time = session.scalar(
        select(func.avg(m.ProcessingJob.duration_s)).where(m.ProcessingJob.status == "succeeded")
    )
    # Confidence is only meaningful where text was recognised (empty cells carry 0 by construction).
    avg_conf = session.scalar(
        select(func.avg(m.TableCell.confidence)).where(m.TableCell.confidence > 0)
    )
    review_tables = (
        session.scalar(
            select(func.count(func.distinct(m.TableCell.table_id))).where(
                m.TableCell.needs_review.is_(True)
            )
        )
        or 0
    )
    review_cells = (
        session.scalar(select(func.count(m.TableCell.id)).where(m.TableCell.needs_review.is_(True)))
        or 0
    )
    since = datetime.now(UTC) - timedelta(days=days)
    day = func.date(m.ProcessingJob.created_at)
    hist = session.execute(
        select(day, func.count(), func.sum(case((m.ProcessingJob.status == "succeeded", 1), else_=0)),
               func.sum(case((m.ProcessingJob.status == "failed", 1), else_=0)))
        .where(m.ProcessingJob.created_at >= since).group_by(day).order_by(day)
    ).all()  # fmt: skip
    kinds = dict(
        session.execute(select(m.Document.kind, func.count()).group_by(m.Document.kind)).all()
    )
    models = session.execute(
        select(m.ProcessingJob.model_version, func.count(), func.avg(m.ProcessingJob.duration_s))
        .where(m.ProcessingJob.status == "succeeded").group_by(m.ProcessingJob.model_version)
    ).all()  # fmt: skip
    return {
        "documents": n_docs,
        "tables": n_tables,
        "jobs_by_status": status_counts,
        "success_rate": (status_counts.get("succeeded", 0) / finished) if finished else None,
        "avg_processing_s": float(avg_time) if avg_time is not None else None,
        "avg_ocr_confidence": float(avg_conf) if avg_conf is not None else None,
        "tables_needing_review": review_tables,
        "cells_needing_review": review_cells,
        "history": [
            {"date": str(d), "total": int(t), "succeeded": int(s or 0), "failed": int(f or 0)}
            for d, t, s, f in hist
        ],
        "document_kinds": {(k or "unknown"): v for k, v in kinds.items()},
        "model_stats": [
            {
                "model": mv or "unknown",
                "jobs": n,
                "avg_duration_s": float(a) if a is not None else None,
            }
            for mv, n, a in models
        ],
    }

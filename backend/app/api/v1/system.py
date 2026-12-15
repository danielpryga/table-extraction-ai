from __future__ import annotations

import json
import logging

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import DB
from app.core.config import get_settings
from app.core.errors import AppError
from app.services import model_info, stats

router = APIRouter(tags=["system"])
log = logging.getLogger(__name__)


@router.get("/health", summary="Liveness: the process is up")
def health():
    return {"status": "ok"}


@router.get("/ready", summary="Readiness: dependencies reachable")
def ready(db: DB):
    s = get_settings()
    checks: dict[str, str] = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        probe = s.storage_dir / ".ready"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok")
        checks["storage"] = "ok"
    except OSError as exc:
        checks["storage"] = f"error: {type(exc).__name__}"
    if s.job_execution == "celery":
        try:
            import redis

            redis.Redis.from_url(s.redis_url, socket_connect_timeout=2).ping()
            checks["redis"] = "ok"
        except Exception as exc:
            checks["redis"] = f"error: {type(exc).__name__}"
    if any(v != "ok" for v in checks.values()):
        raise AppError(503, "not_ready", "Service not ready", checks)
    return {"status": "ready", "checks": checks}


@router.get("/stats/overview", summary="Dashboard aggregates")
def overview(db: DB, days: int = 14):
    return stats.overview(db, max(1, min(days, 365)))


@router.get("/models", summary="Available models and their configuration")
def models():
    return model_info.list_models()


@router.get("/benchmarks", summary="Benchmark runs found in the results directory")
def benchmarks():
    """Reads real result files written by ``benchmarks/run_benchmarks.py``; returns [] if none exist."""
    d = get_settings().benchmarks_dir
    runs = []
    if d.exists():
        for p in sorted(d.glob("*.json")):
            try:
                runs.append({"id": p.stem, **json.loads(p.read_text(encoding="utf-8"))})
            except (OSError, json.JSONDecodeError):
                log.warning("unreadable benchmark file", extra={"path": str(p)})
    return runs


@router.get(
    "/training/runs", summary="Logged fine-tuning runs (metrics.jsonl written by ml/training)"
)
def training_runs():
    """Returns per-epoch metrics of real runs only; [] when nothing has been trained."""
    d = get_settings().training_runs_dir
    out = []
    if d.exists():
        for run in sorted(p for p in d.iterdir() if p.is_dir()):
            f = run / "metrics.jsonl"
            if not f.exists():
                continue
            try:
                rows = [
                    json.loads(line)
                    for line in f.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                meta = (
                    json.loads((run / "meta.json").read_text(encoding="utf-8"))
                    if (run / "meta.json").exists()
                    else {}
                )
            except (OSError, json.JSONDecodeError):
                log.warning("unreadable training run", extra={"path": str(run)})
                continue
            out.append(
                {
                    "id": run.name,
                    "task": meta.get("task", "unknown"),
                    "metrics": [r for r in rows if "epoch" in r],
                }
            )
    return out

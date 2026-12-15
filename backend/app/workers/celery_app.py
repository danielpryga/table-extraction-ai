from celery import Celery

from app.core.config import get_settings

_s = get_settings()
celery_app = Celery(
    "table_extraction_ai", broker=_s.redis_url, backend=_s.redis_url, include=["app.workers.tasks"]
)
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,  # ML jobs are long: don't hoard tasks
    task_time_limit=_s.job_timeout_s + 30,
    task_soft_time_limit=_s.job_timeout_s,
    worker_concurrency=_s.worker_concurrency,
    task_track_started=True,
    broker_connection_retry_on_startup=True,
)

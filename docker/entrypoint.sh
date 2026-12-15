#!/bin/sh
set -eu
case "${1:-api}" in
  api)
    alembic upgrade head
    exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers "${TEA_API_WORKERS:-1}" --proxy-headers
    ;;
  worker)
    exec celery -A app.workers.celery_app.celery_app worker --loglevel="${TEA_LOG_LEVEL:-INFO}" \
      --concurrency="${TEA_WORKER_CONCURRENCY:-1}"
    ;;
  *)
    exec "$@"
    ;;
esac

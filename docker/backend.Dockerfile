# syntax=docker/dockerfile:1.7
# Build context: repository root.   docker build -f docker/backend.Dockerfile -t tea-backend .
FROM python:3.12-slim AS base

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# Extras to install, e.g. "paddle" for PaddleOCR (large; see docs/INSTALL for caveats).
ARG EXTRAS=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    TEA_STORAGE_DIR=/data/storage \
    TEA_ENV=production \
    PYTHONPATH=/srv

RUN apt-get update \
    && apt-get -y upgrade \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-pol curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
# CPU-only torch first, so the generic `torch` requirement is already satisfied (no CUDA wheels).
RUN pip install --upgrade pip setuptools && pip install torch torchvision --index-url ${TORCH_INDEX}

COPY backend/README.md /srv/backend/README.md
COPY backend/pyproject.toml /srv/backend/pyproject.toml
COPY backend/app /srv/backend/app
RUN pip install "/srv/backend${EXTRAS:+[$EXTRAS]}" \
    # build tooling is not needed at runtime and carries its own advisories
    && pip uninstall -y setuptools wheel

COPY backend/alembic.ini /srv/backend/alembic.ini
COPY backend/alembic /srv/backend/alembic
COPY ml /srv/ml
COPY --chmod=0755 docker/entrypoint.sh /srv/entrypoint.sh

RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /data/storage /models \
    && chown -R app:app /data /models /srv
USER app
WORKDIR /srv/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1
ENTRYPOINT ["/srv/entrypoint.sh"]
CMD ["api"]

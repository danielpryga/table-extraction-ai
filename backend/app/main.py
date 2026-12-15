from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import api_router
from app.core.config import get_settings
from app.core.errors import install_error_handlers
from app.core.logging import configure_logging, request_id_var
from app.core.ratelimit import RateLimitMiddleware
from app.db.base import Base
from app.db.session import get_engine

log = logging.getLogger("app.access")


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    if s.database_url.startswith(
        "sqlite"
    ):  # dev/test convenience; PostgreSQL uses Alembic migrations
        from app.db import models  # noqa: F401

        Base.metadata.create_all(get_engine())
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title=s.app_name, version="0.1.0", lifespan=lifespan,
        description="Detect, recognise and extract tables from PDFs, scans and images.",
        docs_url="/api/docs", redoc_url="/api/redoc", openapi_url="/api/openapi.json",
    )  # fmt: skip
    install_error_handlers(app)
    app.add_middleware(
        RateLimitMiddleware,
        default=s.rate_limit_default,
        upload=s.rate_limit_upload,
        upload_path=f"{s.api_prefix}/documents",
        storage_uri=s.rate_limit_storage,
        trust_proxy=s.trust_proxy_headers,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"], allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["Content-Disposition", "X-Request-ID"],
    )  # fmt: skip

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID", "")[:64] or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        log.info("request", extra={"method": request.method, "path": request.url.path,
                                   "status": response.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)})  # fmt: skip
        return response

    app.include_router(api_router, prefix=s.api_prefix)
    return app


app = create_app()

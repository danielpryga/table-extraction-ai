"""Fixed-window rate limiting on top of the ``limits`` library.

Enforced in an ASGI middleware so it applies to every route (slowapi's middleware silently skips
routes registered through included routers). Uploads get a stricter budget.
"""

from __future__ import annotations

from limits import parse
from limits.storage import MemoryStorage, storage_from_string
from limits.strategies import FixedWindowRateLimiter
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.logging import request_id_var

EXEMPT_PATHS = ("/api/v1/health",)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, default: str, upload: str, upload_path: str,
                 storage_uri: str = "memory://", trust_proxy: bool = False) -> None:  # fmt: skip
        super().__init__(app)
        self.storage = (
            MemoryStorage() if storage_uri == "memory://" else storage_from_string(storage_uri)
        )
        self.strategy = FixedWindowRateLimiter(self.storage)
        self.default, self.upload = parse(default), parse(upload)
        self.upload_path, self.trust_proxy = upload_path, trust_proxy

    def _client(self, request: Request) -> str:
        if self.trust_proxy and (fwd := request.headers.get("x-forwarded-for")):
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "OPTIONS" or request.url.path in EXEMPT_PATHS:
            return await call_next(request)
        client = self._client(request)
        checks = [(self.default, "all", client)]
        if request.method == "POST" and request.url.path == self.upload_path:
            checks.append((self.upload, "upload", client))
        for item, scope, key in checks:
            if not self.strategy.hit(item, scope, key):
                reset = int(self.strategy.get_window_stats(item, scope, key).reset_time)
                import time

                retry = max(1, reset - int(time.time()))
                return JSONResponse(
                    {"error": {"code": "rate_limited", "message": f"Rate limit exceeded ({item})",
                               "details": {"retry_after_s": retry}, "request_id": request_id_var.get()}},
                    status_code=429, headers={"Retry-After": str(retry)},
                )  # fmt: skip
        return await call_next(request)

    def reset(self) -> None:
        self.storage.reset()

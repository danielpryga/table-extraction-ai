from fastapi import APIRouter

from app.api.v1 import documents, exports, jobs, system, tables

api_router = APIRouter()
for r in (documents.router, jobs.router, tables.router, exports.router, system.router):
    api_router.include_router(r)

# Architecture

```mermaid
flowchart TB
    subgraph Browser
      SPA[React SPA<br/>TanStack Query, PDF.js, Recharts]
    end
    subgraph Docker Compose
      NGX[nginx<br/>static files, /api proxy, headers]
      API[FastAPI<br/>validation, rate limit, REST]
      W[Celery worker<br/>runs the pipeline]
      PG[(PostgreSQL)]
      RD[(Redis<br/>broker, rate-limit store)]
      ST[(storage volume<br/>uploads, page images)]
      ML[(models volume<br/>HF cache)]
    end
    SPA --> NGX --> API
    API --> PG
    API -->|enqueue| RD --> W
    W --> PG
    W --> ST
    W --> ML
    API --> ST
```

## Layers

| Layer | Location | Notes |
|---|---|---|
| ML library | `ml/` | No web dependencies; usable from a notebook. Entry point `ml.pipeline.TableExtractionPipeline`. |
| API | `backend/app/api/v1` | Thin routes; services and repositories hold logic and SQL. Error envelope `{error:{code,message,details,request_id}}`. |
| Jobs | `backend/app/services/processing.py`, `workers/` | `TEA_JOB_EXECUTION=celery` (Compose), `thread` (single process, no Redis; default for local dev) or `inline` (tests). Retries for transient errors, permanent errors classified, cooperative cancellation, idempotent result clearing. |
| Persistence | `backend/app/db`, `alembic/` | SQLAlchemy 2, 11 tables, SQLite for dev/tests, PostgreSQL in Compose and CI (migration verified on both). |
| Frontend | `frontend/src` | Pure grid operations in `lib/tableOps.ts` (undo/redo, merge/split), one selection key shared by overlay and editor. |
| Evaluation | `ml/evaluation`, `benchmarks/` | Metrics, oracle detectors/recognisers that isolate one stage, experiment runner, report generator. |

Design decisions and deviations from the original stack are in [`architecture/DECISIONS.md`](architecture/DECISIONS.md);
diagrams: [`diagrams/pipeline.md`](diagrams/pipeline.md), [`diagrams/data-model.md`](diagrams/data-model.md).

## REST API (prefix `/api/v1`, interactive docs at `/api/docs`)

| Method and path | Purpose |
|---|---|
| `POST /documents` | upload (multipart `file` + JSON `options`), returns document and queued job |
| `GET /documents`, `GET/DELETE /documents/{id}` | list (search, paging), detail, delete |
| `GET /documents/{id}/file`, `/pages/{n}/image`, `/pages/{n}/words` | original file, rendered page, OCR/native words |
| `GET /documents/{id}/tables`, `GET/PUT /tables/{id}` | detected tables; replace a table's grid (validated, versioned) |
| `PATCH /tables/{id}/cells/{cell}`, `GET /tables/{id}/corrections` | edit one cell; audit trail |
| `GET /jobs`, `GET /jobs/{id}`, `/jobs/{id}/metrics` | history and timing/memory metrics |
| `POST /jobs/{id}/cancel`, `/jobs/{id}/reprocess` | cancel; reprocess with new options |
| `POST /documents/{id}/exports`, `GET /exports`, `/exports/{id}/download` | create/download/list exports |
| `GET /health`, `/ready`, `/stats/overview`, `/models`, `/benchmarks`, `/training/runs` | operations and Model Lab data |

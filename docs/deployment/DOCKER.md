# Docker deployment

One command starts the whole application and keeps it running:

```bash
cp .env.example .env        # then set POSTGRES_PASSWORD
docker compose up -d --build
```

Open <http://localhost:8080> (API docs: <http://localhost:8080/api/docs>).

## What runs

The Compose project is named **`table-extraction-ai`** (fixed by `name:` in `docker-compose.yml`), so Docker
Desktop always shows a single application with these containers:

| Service | Image | Role | Published port |
|---|---|---|---|
| `frontend` | `table-extraction-ai-frontend` (nginx + built SPA) | UI, reverse proxy for `/api` | `127.0.0.1:8080` |
| `backend` | `table-extraction-ai-backend` | FastAPI API, runs migrations at start | none |
| `worker` | same image | Celery worker: runs the ML pipeline | none |
| `postgres` | `postgres:16-alpine` | documents, tables, jobs | none |
| `redis` | `redis:7-alpine` | Celery broker/result store, rate-limit counters | none |

Only the frontend publishes a port, and only on the loopback interface. PostgreSQL and Redis are reachable
only from the Compose network.

> **The application has no authentication.** `TEA_BIND_ADDRESS` defaults to `127.0.0.1` for that reason.
> Set it to `0.0.0.0` only behind a reverse proxy that authenticates users and terminates TLS.

## Persistence

All state is in named volumes (prefixed with the project name):

| Volume | Mounted at | Contents |
|---|---|---|
| `table-extraction-ai_pgdata` | postgres `/var/lib/postgresql/data` | database |
| `table-extraction-ai_storage` | backend/worker `/data/storage` | uploaded documents, page images, exports |
| `table-extraction-ai_models` | backend/worker `/models` | Hugging Face model cache (about 0.5 GB after first use) |
| `table-extraction-ai_redisdata` | redis `/data` | append-only file, so queued jobs survive a restart |

Verified behaviour (see "Verification log" below): documents, tables, edits and exports survive
`docker compose restart`, `docker compose stop` / `up -d`, `docker compose down` / `up -d`, and recreation of
the containers with `docker compose up -d --force-recreate`. Models are downloaded once into the `models`
volume and are not downloaded again.

**Destroying data.** `docker compose down -v` and `docker volume rm` delete the volumes and with them every
document and table. Do not run them unless you want a clean slate. Prefer `docker compose stop` and
`docker compose down` (without `-v`).

## Restart behaviour

Every service has `restart: unless-stopped`: containers come back after a crash and after Docker/OS restart
unless you stopped them explicitly. Docker Desktop must be set to start at login for the stack to return after
a reboot. `docker compose down` removes the containers (the application disappears from the Docker Desktop
list until the next `up -d`), but not the volumes or images.

Health checks: postgres (`pg_isready`), redis (`redis-cli ping`), backend (`/api/v1/health`, image `HEALTHCHECK`), worker (`celery inspect ping`), frontend (nginx `/healthz`). Start order follows
`depends_on: condition: service_healthy`.

Graceful shutdown: backend and worker use `stop_grace_period: 60s`, so a running job can finish its current
step. The worker acknowledges tasks late (`task_acks_late`), so a job interrupted anyway is redelivered by
Redis after its visibility timeout (1 hour by default); use Reprocess in the UI to retry sooner.

Logs use the `json-file` driver with rotation (10 MB x 5 files per container).

## Configuration

Set variables in `.env` (never commit it). Compose reads:

| Variable | Default | Meaning |
|---|---|---|
| `POSTGRES_PASSWORD` | required | database password |
| `TEA_HTTP_PORT` | `8080` | published port |
| `TEA_BIND_ADDRESS` | `127.0.0.1` | interface the port is bound to |
| `TEA_BACKEND_MEM_LIMIT` | `6g` | memory limit for backend and worker (each) |
| `TEA_BACKEND_CPUS` | `4` | CPU limit for backend and worker (each) |
| `TEA_DB_MEM_LIMIT` | `1g` | memory limit for postgres |
| `TEA_INFERENCE_DEVICE` | `cpu` | `cpu` is the tested default |
| `TEA_CORS_ORIGINS` | `http://localhost:8080` | allowed browser origins (comma separated) |
| `TEA_BUILD_EXTRAS` | empty | Python extras baked into the image, e.g. `paddle` |

Application settings (`TEA_*`, see `backend/app/config.py`) can be added to the `environment:` of the
`x-backend` block. Do not put secrets in the compose file.

### OCR engines

The backend image contains **Tesseract 5 with English and Polish data** (`tesseract-ocr-pol`). PaddleOCR is
an optional extra because of its size: `TEA_BUILD_EXTRAS=paddle docker compose build backend`. Without it the
UI offers native PDF text and Tesseract only; the engine list at `/api/v1/models` shows what is available.

### GPU

The images are CPU-only and CPU is the only verified configuration. `docker-compose.gpu.yml` (CUDA) exists but
has not been run: the reference machine has an AMD GPU without CUDA.

## Everyday commands

```bash
docker compose ps                         # state and health
docker compose logs --tail=100 -f worker # follow one service
docker compose restart backend worker    # restart without losing data
docker compose stop && docker compose up -d   # stop and start again
docker compose up -d --build              # rebuild after pulling new code (data is kept)
docker compose up -d --force-recreate     # recreate containers from the same images
```

### Update

```bash
git pull
docker compose up -d --build
```

Database migrations run automatically when the backend starts. Back up first when upgrading across versions.

### Back up and restore

```bash
# database
docker compose exec -T postgres pg_dump -U tea tea > backup-$(date +%F).sql
# uploaded files and exports
docker run --rm -v table-extraction-ai_storage:/data -v "$PWD":/backup alpine \
  tar czf /backup/storage-$(date +%F).tgz -C /data .

# restore the database into a running stack
docker compose exec -T postgres psql -U tea tea < backup.sql
```

### Resource limits

Defaults assume a machine with 16 GB RAM or more. Table detection needs about 2-3 GB per job; if the worker
is killed (`docker inspect` shows `OOMKilled`), raise `TEA_BACKEND_MEM_LIMIT`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `docker compose up` stops with "set POSTGRES_PASSWORD" | create `.env` from `.env.example` |
| Port 8080 already in use | set `TEA_HTTP_PORT` in `.env` |
| UI loads, jobs stay "queued" | `docker compose logs worker`; the worker health check must be `healthy` |
| First job is slow | the model weights (about 0.5 GB) are downloaded into the `models` volume once |
| App not visible in Docker Desktop | it was brought down: `docker compose up -d` |
| Cannot reach from another machine | by design; see the authentication note above |
| Downloads fail with TLS errors behind a corporate proxy | add the proxy CA to the image build or pre-populate the `models` volume |

## Safe operations on a live installation

Never run these against an installation whose data you want to keep: `docker compose down -v`,
`docker volume prune`, `docker system prune`, `docker image prune -a`, `docker container prune`.

## Verification log (2026-12-15, Docker Desktop 29.7 on Windows 11)

Run against the primary stack with data in the volumes; no volume or image was removed.

| Check | Result |
|---|---|
| `docker compose up -d --build` | all five services `healthy`; frontend published only as `127.0.0.1:8080->8080`; postgres, redis, backend, worker not published |
| `http://localhost:8080`, `/healthz`, `/api/v1/ready` | HTTP 200 |
| `docker compose restart` | 31 documents / 30 tables before and after |
| `docker compose stop`, then `up -d --force-recreate --wait` | backend exited with code 0 on stop; 31 documents / 30 tables after; models still cached (`weights_cached: true` for all three) |
| Real workflow after recreation (Playwright, 4 tests) | upload, Celery job with Table Transformer, edit, export CSV and XLSX passed; the saved XLSX was validated with openpyxl (`scripts/validate_xlsx.py`: valid workbook, edited value present, no live formulas) |
| Restart policy, limits | `unless-stopped`; backend `Memory` 6 GiB and 4 CPUs (`docker inspect`) |
| Backend user | uid 10001 (non-root) |

Not verified: behaviour across a host reboot, and `TEA_BUILD_EXTRAS=paddle` inside the deployed image (PaddleOCR was
tested in the separate test image).

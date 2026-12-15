# Table Extraction AI: notes for Claude Code

Open-source document-intelligence platform: PDFs/scans/images -> structured, editable tables.
Python 3.12 (FastAPI, SQLAlchemy, Celery, PyTorch, Table Transformer), React 19 + TypeScript + Vite.
Everything in the repo is written in English.

## Layout

- `ml/`: ML library without web dependencies (`pipeline.py` is the entry point; `models/`, `ocr/`, `preprocessing/`,
  `reconstruction/`, `export/`, `evaluation/`, `datasets/`, `training/`). Tests in `ml/tests`.
- `backend/app/`: API (`api/v1`), services, repositories, Celery worker. Tests in `backend/tests`.
- `frontend/`: SPA (`src`), Vitest tests (`tests`), Playwright (`e2e`).
- `benchmarks/`: runners, `results/*.json`, generated `RESULTS.md`. `scripts/`: dataset download, fixtures, examples.
- `docker/`, `docker-compose.yml`, `nginx/`: deployment. `docs/`: architecture, API, deployment, development.

## Commands

```bash
make install            # backend (CPU torch) + frontend deps
make lint               # ruff, mypy, eslint, prettier, tsc
make test-backend       # fast tests + coverage (floor 85% branch)
make test-frontend      # vitest + coverage (floor 80% statements)
make test-models        # real TATR tests (downloads weights)
make up                 # docker compose up -d --build --wait  -> http://localhost:8080
make benchmark          # synthetic benchmark (~15 min CPU)
```

On Windows use `backend/.venv/Scripts/python.exe`; run pytest from `backend/` with `PYTHONPATH=".:.."`.
Behind TLS-intercepting proxies set `PIP_USE_FEATURE=truststore`.

## Rules

- Never fabricate results. Every number in docs comes from `benchmarks/results/*.json` and `benchmarks/reports/*.json`; synthetic and real
  data are reported separately. Pretrained TATR was trained on PubTables-1M, so PubTables-1M results are not
  independent generalisation.
- Do not weaken coverage floors, tests, or lint rules to get a green build; do not suppress a scanner
  finding without a documented reason (`docs/SECURITY_SCANS.md`).
- Keep CPU the verified default. Do not claim CUDA/ROCm/DirectML support without running it.
- No weights, datasets, `.env`, volumes or logs in git. Model revisions are pinned in `ml/models/tatr.py`.
- OCR output is never silently replaced: user edits keep `original_text`.
- The app has no authentication: keep the published port on `127.0.0.1`.
- Never run `docker compose down -v`, `docker volume prune`, `docker system prune` against a live install.
- Make the smallest correct change; match the existing style (ruff format, Prettier).

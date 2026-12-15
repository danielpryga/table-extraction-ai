# Development setup

Requirements: Python 3.12, Node 22+ (24 tested), Docker (optional, for the full stack and OCR engines).

```bash
git clone <repo> && cd table-extraction-ai
make install                 # editable backend install (CPU torch) + npm ci
```

Manual equivalent:

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install -e "backend[dev,synthetic,onnx]" --extra-index-url https://download.pytorch.org/whl/cpu
cd frontend && npm ci
```

Windows: use `backend\.venv\Scripts\python.exe`. Behind a TLS-intercepting proxy set
`PIP_USE_FEATURE=truststore` for pip.

## Run without Docker

```bash
# backend: SQLite, jobs in a thread, no Redis
cd backend
TEA_DATABASE_URL=sqlite:///./data/app.db TEA_JOB_EXECUTION=thread \
  PYTHONPATH=".:.." ../backend/.venv/bin/python -m uvicorn app.main:app --port 8000
# frontend (proxies /api to :8000)
cd frontend && npm run dev
```

The first extraction downloads the pinned Table Transformer weights (about 0.5 GB) to the Hugging Face cache.

## Optional OCR engines

* Tesseract: install the binary with the `eng` and `pol` language data (Debian: `tesseract-ocr`,
  `tesseract-ocr-pol`; Windows: UB Mannheim build) and `pip install pytesseract` (already a dependency).
* PaddleOCR: `pip install -e "backend[paddle]"` (large). Models download on first use.
* Both are preinstalled in the Docker test image, see [TESTING.md](TESTING.md).

## Code quality

`make lint` runs ruff (lint and format check), mypy (`backend/app` and `ml`, with `check_untyped_defs`), ESLint, Prettier and `tsc`.
Settings live in `backend/pyproject.toml` and `frontend/`.

## Configuration

Backend settings are environment variables prefixed `TEA_` (see `backend/app/config.py`); list values are
comma separated. `.env.example` documents the Docker-level variables.

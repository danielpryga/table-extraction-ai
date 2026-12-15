# Table Extraction AI

Detect, recognise and extract tables from PDFs, scans and images into structured, **editable** data, and
measure how well it works. An open-source document-intelligence platform: Table Transformer for detection and structure,
native text or OCR for content, a React review workspace, six export formats, and a reproducible evaluation harness.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Status:** version 0.1.0, built and verified on one machine (Windows 11, CPU only). CI workflows are written but **have not run yet**
> (the repository has not been pushed), so there are no CI badges. All measurements are on **synthetic** documents; see [Limitations](#limitations).

![Split-screen viewer with synchronised overlay and editable table](docs/screenshots/05-structure-recognition.png)

| | |
|---|---|
| ![Review queue on a noisy scan](docs/screenshots/07-ocr-confidence.png) | ![Benchmark results in the model lab](docs/screenshots/09-benchmark-results.png) |

More: [screenshot gallery](docs/screenshots/README.md) (13 real captures, light/dark/mobile).

## What it does

1. **Upload** PDF, PNG, JPEG or TIFF (validated by content, with size, page and pixel limits).
2. **Analyse** the file: native text, scanned, hybrid or image.
3. **Preprocess** scans: orientation, deskew, perspective, denoise, contrast (skipped for geometry on native-text pages).
4. **Detect** tables (Table Transformer, or a classical OpenCV baseline) and **recognise structure** (rows, columns, headers, spans).
5. **Read text** from the PDF text layer, Tesseract or PaddleOCR (English, Polish).
6. **Reconstruct** cells, spans and column types (integer, decimal, currency, percent, date; ambiguous dates are flagged).
7. **Flag** uncertain cells for review instead of guessing.
8. **Review and edit** in a split-screen workspace; **export** to XLSX, CSV, JSON, HTML, Markdown or Parquet.

```mermaid
flowchart LR
    A[Upload] --> B[Analyse] --> C[Preprocess] --> D[Detect tables] --> E[Structure] --> F[OCR / native text] --> G[Reconstruct cells] --> H[Validate] --> I[Review and export]
```

More diagrams: [pipeline](docs/diagrams/pipeline.md), [data model](docs/diagrams/data-model.md), [architecture](docs/ARCHITECTURE.md).

## Quick start (Docker, CPU)

```bash
cp .env.example .env            # set POSTGRES_PASSWORD
docker compose up --build       # model weights are downloaded from Hugging Face on first use
```

Open <http://localhost:8080> (API docs at `/api/docs`). Services: PostgreSQL, Redis, API, Celery worker, nginx + SPA.
This exact stack was started and exercised end to end (upload through nginx, Celery job, PostgreSQL, XLSX export) on the author's machine.
`TEA_BUILD_EXTRAS=paddle` bakes PaddleOCR into the image (large; see limitations). GPU: `docker-compose.gpu.yml` is provided but **untested**.

## Local development

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install -e "backend[dev,synthetic,onnx]" --extra-index-url https://download.pytorch.org/whl/cpu
# Windows: use backend\.venv\Scripts\ ; if pip rejects your proxy's certificate: PIP_USE_FEATURE=truststore
cd backend && ../backend/.venv/bin/uvicorn app.main:app --reload     # thread executor + SQLite, no Redis needed
cd frontend && npm ci && npm run dev                                   # http://localhost:5173, proxies /api
```

Try it with the generated [`examples/`](examples/README.md) (nine documents with ground truth).

## Results (measured, synthetic data, CPU)

From [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) (generated from `benchmarks/results/synthetic-benchmark.json`;
Ryzen 7 5700G, 2026-12-15, 30 test documents for detection/structure, 8 for OCR/preprocessing). Reproduce with `make benchmark`.

| Experiment | Result |
|---|---|
| Detection, Table Transformer | P 1.00, R 1.00, mAP@.5:.95 0.856, 0.37 s/page |
| Detection, classical OpenCV | P 1.00, **R 0.33** (only fully ruled tables), 0.05 s/page |
| Structure (native text) | TEDS 0.863, GriTS-Top 0.917, GriTS-Con 0.905, cell accuracy 0.711 |
| Structure by borders (TEDS) | full 0.930, horizontal 0.841, none 0.817 (cell accuracy 0.874 / 0.756 / 0.503) |
| OCR, PaddleOCR (scans) | CER 0.010, cell exact match 0.923, ~13 s/document |
| OCR, Tesseract | **not measured**: binary not installed on the benchmark machine |
| Preprocessing (rotated noisy scans) | cell exact match 0.559 raw to 0.739 with deskew |

TEDS and GriTS match the original reference implementations on 29 reference-computed cases (see [metric verification](docs/development/METRICS.md)); the numbers above were produced after that port.
Details, caveats and failure modes: [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md).

## Quality checks (what was actually run)

| Check | Result (2026-12-15, local) |
|---|---|
| Backend + ML tests | 252 passed including 5 real-model tests; 247 fast tests run in CI mode |
| Backend + ML coverage (branch) | **89%** all tests, **86%** fast tests (CI gate: 85%). Weakest: Tesseract/PaddleOCR engines (~35%, binaries/extras absent), `ml/training/train.py` loop (37% without the real-model smoke test) |
| Frontend tests | 59 Vitest + Testing Library + MSW tests; coverage 83.8% statements, 74.0% branches (shadcn-style `ui/` primitives, `main.tsx` and the PDF.js wrapper are excluded) |
| End-to-end | 4 Playwright tests passed against the Docker stack (real models) |
| Static analysis | ruff, mypy (84 files), ESLint (0 errors, 5 warnings), Prettier, tsc: clean |
| Security | Bandit 0 issues; pip-audit and Trivy findings were fixed, one Trivy item remains: see [docs/SECURITY_SCANS.md](docs/SECURITY_SCANS.md) |
| PostgreSQL | Alembic migration and the full flow verified on PostgreSQL 16 in Compose |
| GitHub Actions | written, **not yet executed** |

## Project layout

```
backend/    FastAPI app, SQLAlchemy models, Alembic, Celery tasks, API tests
ml/         Pipeline library: documents, preprocessing, TATR, OCR, reconstruction, export, evaluation, training
frontend/   React + TypeScript + Vite + Tailwind SPA, Vitest tests, Playwright e2e and screenshot script
benchmarks/ Benchmark CLI, report generator, committed measured results
scripts/    Dataset downloader, example generator, link checker
examples/   Nine synthetic documents with ground truth
docker/ nginx/ .github/   Images, proxy config, CI
```

Common tasks: `make help`.

## Training and data

`python -m ml.training.train --config ml/configs/structure.yaml` fine-tunes the structure or detection model on the synthetic data
(seeded, document-level splits with leakage assertions, early stopping, `metrics.jsonl` per epoch, best checkpoint). Only a 2-epoch smoke run was
executed; **no model has been trained to convergence and no training curves are claimed**. The Model Lab shows curves only from real `runs/*/metrics.jsonl`.
`python scripts/download_datasets.py list` shows the supported public datasets (PubTables-1M, FinTabNet.c); none was downloaded for the reported results.
Optional ONNX export with a numerical parity check: `python -m ml.inference.onnx_export`.

## Security

Content-based file validation, size/page/pixel limits (decompression-bomb guard), path-traversal-safe storage, formula-injection-safe exports,
rate limiting, CORS allow-list, non-root containers. **There is no authentication**: keep it on a trusted network or behind your own auth proxy.
See [SECURITY.md](SECURITY.md).

## Limitations

- Everything above was measured on **synthetic** documents; real-world accuracy will be lower and is unmeasured.
- Borderless tables are the weakest case (only 40% of borderless tables got the right shape in the benchmark).
- OCR confidence does not catch every error (a dropped diacritic was read with 0.94+ confidence).
- 180-degree page flips and individually rotated tables are not handled; multi-page tables are not merged.
- Only CPU was tested. The AMD GPU on the development machine was not used; ROCm/DirectML are not claimed.
- PaddleOCR is slow on CPU and its dependencies can conflict with other OpenCV builds, so it is optional.
- Single-user: no authentication or tenancy. The production JS bundle is large (PDF.js) and not yet code-split.

Roadmap: [ROADMAP.md](ROADMAP.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Licence: [MIT](LICENSE);
third-party components and model licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Cite: [CITATION.cff](CITATION.cff).

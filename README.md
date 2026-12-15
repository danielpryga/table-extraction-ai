# Table Extraction AI

Detect, recognise and extract tables from PDFs, scans and images into structured, **editable** data, and
measure how well it works. An open-source document-intelligence platform: Table Transformer for detection and structure,
native text or OCR for content, a React review workspace, six export formats, and a reproducible evaluation harness.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Backend](https://github.com/danielpryga/table-extraction-ai/actions/workflows/backend.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/backend.yml)
[![Frontend](https://github.com/danielpryga/table-extraction-ai/actions/workflows/frontend.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/frontend.yml)
[![E2E](https://github.com/danielpryga/table-extraction-ai/actions/workflows/e2e.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/e2e.yml)
[![ML](https://github.com/danielpryga/table-extraction-ai/actions/workflows/ml.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/ml.yml)
[![Docker](https://github.com/danielpryga/table-extraction-ai/actions/workflows/docker.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/docker.yml)
[![Security](https://github.com/danielpryga/table-extraction-ai/actions/workflows/security.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/security.yml)
[![Docs](https://github.com/danielpryga/table-extraction-ai/actions/workflows/docs.yml/badge.svg)](https://github.com/danielpryga/table-extraction-ai/actions/workflows/docs.yml)

> **Status:** early-stage open-source ML engineering project (v0.1.0). Built and verified on one machine (Windows 11, CPU only, Docker Desktop).
> Not production-hardened: there is no authentication. Synthetic and real-data results are reported separately; the real-data
> subset is **in-distribution for the pretrained model** (see [Results](#results-measured-cpu)).

![Split-screen viewer with synchronised overlay and editable table](docs/screenshots/05-structure-recognition.png)

| | |
|---|---|
| ![Review queue on a noisy scan](docs/screenshots/07-ocr-confidence.png) | ![Benchmark results in the model lab](docs/screenshots/09-benchmark-results.png) |

![Demo: upload, extraction, edit, Excel export](docs/demo/demo.gif)

The GIF is a real screen recording of the running app (`make demo`). More: [screenshot gallery](docs/screenshots/README.md) (13 real captures, light/dark/mobile).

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
docker compose up -d --build    # restarts automatically; model weights are downloaded on first use
```

Open <http://localhost:8080> (API docs at `/api/docs`). Compose project `table-extraction-ai`: PostgreSQL, Redis, API, Celery worker,
nginx + SPA, with named volumes for the database, uploads, Redis and the model cache. The port is bound to `127.0.0.1` (no
authentication). The image ships Tesseract 5 with English and Polish data; PaddleOCR is an opt-in build (`TEA_BUILD_EXTRAS=paddle`).
Details, persistence checks and troubleshooting: [docs/deployment/DOCKER.md](docs/deployment/DOCKER.md).

### Hardware

CPU only is the verified configuration (Ryzen 7 5700G, 16 threads, 32 GB RAM). Table detection and structure take about 0.2-0.4 s per
table crop; a full page takes a few seconds; PaddleOCR on scans takes 13-23 s per document. The backend container is limited to
6 GB RAM and 4 CPUs by default (`.env`). The weights are about 0.5 GB. CUDA, ROCm and DirectML are **not tested** (the development GPU is AMD).

## Local development

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install -e "backend[dev,synthetic,onnx]" --extra-index-url https://download.pytorch.org/whl/cpu
# Windows: use backend\.venv\Scripts\ ; if pip rejects your proxy's certificate: PIP_USE_FEATURE=truststore
cd backend && ../backend/.venv/bin/uvicorn app.main:app --reload     # thread executor + SQLite, no Redis needed
cd frontend && npm ci && npm run dev                                   # http://localhost:5173, proxies /api
```

Try it with the generated [`examples/`](examples/README.md) (nine documents with ground truth).

## Results (measured, CPU)

Everything below comes from `benchmarks/results/*.json` and `benchmarks/reports/*.json`; the full tables, slices, error analysis images
and caveats are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). Reproduce with `make benchmark` and
[docs/development/TESTING.md](docs/development/TESTING.md).

### Synthetic documents (generator in this repo; 30 test documents, 8 for OCR/preprocessing)

| Experiment | Result |
|---|---|
| Detection, Table Transformer | P 1.00, R 1.00, mAP@.5:.95 0.856, 0.37 s/page |
| Detection, classical OpenCV | P 1.00, **R 0.33** (only fully ruled tables), 0.05 s/page |
| Structure (native text) | TEDS 0.863, GriTS-Top 0.917, GriTS-Con 0.905, cell accuracy 0.711 |
| Structure by borders (TEDS) | full 0.930, horizontal 0.841, none 0.817 (right table shape: 80% / 70% / 40%) |
| Preprocessing (rotated noisy scans, PaddleOCR) | cell exact match 0.559 raw to 0.739 with deskew |

### Real tables: 300-table PubTables-1M validation subset (CDLA-Permissive-2.0, seed 20261215)

> **Not independent generalisation.** Table Transformer was trained on PubTables-1M and the validation split comes from the same corpus;
> whether any of these tables were seen in training cannot be verified. Ground truth cells are derived from the dataset's boxes and words with this
> project's reconstruction code, not the official canonical cell list. FinTabNet.c was not evaluated.

| Experiment | Result |
|---|---|
| Structure, oracle detection, dataset words | TEDS 0.974, GriTS-Top 0.983, GriTS-Con 0.984, cell accuracy 0.936, exact table 0.823, 0.28 s/table (median) |
| Slices (TEDS) | no ruling lines 0.981, horizontal rules 0.972, full grid 0.955 (n=16); merged cells 0.961, no merged cells 0.989; multi-level header 0.966; >= 80 cells 0.960 |
| Detection on table crops (easy setting) | TATR P 0.97 / R 1.00, mAP@.5:.95 0.981; classical OpenCV R 0.29 (R 0.24-0.28 on tables without full grids) |
| OCR on the real images (30 tables, oracle structure) | PaddleOCR CER 0.048, cell exact 0.887, 22.8 s/table; Tesseract CER 0.493, cell exact 0.206 (low-resolution crops) |

On real tables the borderless weakness seen in the synthetic benchmark did **not** reproduce, so the synthetic generator should not be read as a
proxy for real-world difficulty. Controlled experiments (thresholds, per-class thresholds, span assignment, word-aware boundary snapping,
alternative checkpoints) did not justify changing the baseline: see RESULTS.md.

### OCR: native text vs Tesseract vs PaddleOCR (synthetic scans, 12 documents per language)

| Engine | English CER / cell exact | Polish CER / cell exact | Polish diacritic accuracy |
|---|---|---|---|
| native PDF text | 0.000 / 1.000 | 0.000 / 1.000 | 1.000 |
| Tesseract (`pol` model, default when Polish is requested) | 0.044 / 0.782 | 0.037 / 0.835 | 0.990 |
| Tesseract `eng` on Polish text | 0.050 / 0.767 | 0.102 / 0.481 | 0.000 (`ł` read as `t`) |
| PaddleOCR | 0.000 / 1.000 | 0.005 / 0.975 | 0.935 |

The comparison exposed two bugs that are now fixed: Tesseract page-segmentation mode 6 returned almost nothing on ruled tables (CER 0.87 vs 0.05 with
mode 11), and the joined `eng+pol` model degraded Polish. Confidence is informative but not calibrated (see RESULTS.md for ECE).

### Metric verification

TEDS and GriTS match the original reference implementations to 1e-9 on 29 reference-computed cases ([details and remaining differences](docs/development/METRICS.md)).
An earlier own GriTS heuristic and a TEDS denominator that counted the table root were replaced; the structure numbers above were re-measured afterwards.

## Quality checks (what was actually run, 2026-12-15, local)

| Check | Result |
|---|---|
| Backend + ML tests | 298 passed, 5 skipped locally (the skipped ones need the Tesseract binary; they pass in the Docker test image together with the PaddleOCR tests) |
| Backend + ML coverage | **90.3% branch** (gate 85%); `ml/ocr/paddle.py` and `tesseract.py` 100% in the test image |
| Frontend | 59 Vitest tests, 83.65% statements (gate 80%); ESLint 0 problems, Prettier, tsc clean. Entry bundle 1,377 kB to 329 kB (gzip 408 to 105 kB) by lazy-loading routes and PDF.js |
| End to end | 4 Playwright tests against the Docker stack with the real models, including edit and XLSX export; the XLSX is validated with openpyxl |
| Static analysis | ruff, mypy (86 files), Bandit (0 medium/high), npm audit 0, pip-audit clean, Trivy and Gitleaks: see [docs/SECURITY_SCANS.md](docs/SECURITY_SCANS.md) |
| PostgreSQL | Alembic migration and the full flow verified on PostgreSQL 16 in Compose |
| GitHub Actions | see the badges above and the Actions tab |

## Project layout

```
backend/    FastAPI app, SQLAlchemy models, Alembic, Celery tasks, API tests
ml/         Pipeline library: documents, preprocessing, TATR, OCR, reconstruction, export, evaluation, training
frontend/   React + TypeScript + Vite + Tailwind SPA, Vitest tests, Playwright e2e and screenshot script
benchmarks/ Benchmark CLIs, report generator, measured results (results/ = Model Lab data, reports/ = OCR, real-data and experiment reports)
scripts/    Dataset download and subset preparation, metric fixtures, XLSX validator, demo GIF, link checker
examples/   Nine synthetic documents with ground truth
docs/       Architecture, API guide, deployment, development, screenshots, demo
tests/      Index of the test suites (they live next to the code)
docker/ nginx/ .github/   Images, proxy config, CI
```

Common tasks: `make help`.

## Training and data

`python -m ml.training.train --config ml/configs/structure.yaml` fine-tunes the structure or detection model on the synthetic data
(seeded, document-level splits with leakage assertions, early stopping, `metrics.jsonl` per epoch, best checkpoint). Only a 2-epoch smoke run has been
executed; **no model has been trained to convergence, no real-data fine-tune was run, and no training curves are claimed**. The Model Lab shows curves only from real `runs/*/metrics.jsonl`.
Public datasets: `python scripts/download_datasets.py list` (PubTables-1M and FinTabNet.c, both CDLA-Permissive-2.0); only the PubTables-1M structure validation
split was downloaded for the real-data results. Optional ONNX export with a numerical parity check: `python -m ml.inference.onnx_export`.

## API usage

```bash
curl -F file=@examples/01_bordered_simple.pdf http://localhost:8080/api/v1/documents       # upload, returns document and job
curl http://localhost:8080/api/v1/documents/$DOC_ID/tables                                  # extracted tables
curl -X POST -H 'Content-Type: application/json' -d '{"format":"xlsx"}' \
     http://localhost:8080/api/v1/documents/$DOC_ID/exports -o tables.xlsx                  # export
```

Full guide with options, polling and Python examples: [docs/api/README.md](docs/api/README.md). Example input and expected output:
[`examples/`](examples/README.md) (PDF with `.expected.csv` ground truth).

## Models

| Model | Use | Licence | Revision (pinned) |
|---|---|---|---|
| `microsoft/table-transformer-detection` | table detection | MIT | `2357cbe` |
| `microsoft/table-transformer-structure-recognition-v1.1-all` | rows, columns, headers, spans | MIT | `7587a7e` |
| Tesseract 5 (`eng`, `pol`), PaddleOCR (PP-OCRv6) | OCR | Apache-2.0 | system package / pip |

Model and data cards: [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md).

## Security

Content-based file validation, size/page/pixel limits (decompression-bomb guard), path-traversal-safe storage, formula-injection-safe exports,
rate limiting, CORS allow-list, non-root containers. **There is no authentication**: keep it on a trusted network or behind your own auth proxy.
See [SECURITY.md](SECURITY.md).

## Limitations

- The real-data benchmark is in-distribution for the pretrained structure model, covers one dataset (a 300-table subset), evaluates structure on
  table crops and text from the dataset's words; page-level detection on real pages and FinTabNet.c were not evaluated.
- Synthetic results are limited to one generator; the borderless weakness it shows did not appear on real tables.
- OCR confidence is not calibrated and does not catch every error (a dropped diacritic can have 0.94+ confidence).
- 180-degree page flips and individually rotated tables are not handled; multi-page tables are not merged.
- Only CPU was tested; no CUDA, ROCm or DirectML result exists. No real-data fine-tune was run.
- PaddleOCR is slow on CPU (13-23 s per document) and optional in the Docker image.
- Single-user, **no authentication**; unfixed OS-level CVEs in the base image are listed in [docs/SECURITY_SCANS.md](docs/SECURITY_SCANS.md).

Roadmap: [ROADMAP.md](ROADMAP.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Licence: [MIT](LICENSE);
third-party components and model licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Cite: [CITATION.cff](CITATION.cff).

## References

- B. Smock, R. Pesala, R. Abraham. *PubTables-1M: Towards comprehensive table extraction from unstructured documents.* CVPR 2022.
- B. Smock, R. Pesala, R. Abraham. *Aligning benchmark datasets for table structure recognition (GriTS, FinTabNet.c).* ICDAR 2023.
- X. Zhong, E. ShafieiBavani, A. Jimeno Yepes. *Image-based table recognition: data, model, and evaluation (PubTabNet, TEDS).* ECCV 2020.
- N. Carion et al. *End-to-end object detection with transformers (DETR).* ECCV 2020.

## Citation

```bibtex
@software{table_extraction_ai,
  title   = {Table Extraction AI},
  author  = {danielpryga},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/danielpryga/table-extraction-ai}
}
```

See also [CITATION.cff](CITATION.cff).

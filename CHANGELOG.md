# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-15

Early-stage release. Every figure is in `benchmarks/RESULTS.md`; real-data results are in-distribution for the pretrained model.

### Validation and hardening in this release
- TEDS aligned with PubTabNet; GriTS replaced by a port of the reference factored algorithm; regression fixtures computed by the reference code.
- Real-data benchmark (300 PubTables-1M validation tables), per-language OCR comparison, structure experiments against a preserved baseline (no model change justified).
- Tesseract: sparse-text page segmentation (mode 6 failed on ruled tables) and the Polish model for Polish text (the joined `eng+pol` model dropped `ł`).
- Docker: fixed project name, localhost-only published port, restart policies, resource limits, log rotation, Redis persistence, Alpine/Debian security upgrades.
- Frontend: lazy-loaded routes and PDF.js (entry bundle 1,377 kB to 329 kB), ESLint warnings fixed, 80% statement coverage gate.
- Real Tesseract/PaddleOCR integration tests, XLSX validation script, demo recording, API/deployment/development docs.

### Added
- End-to-end extraction pipeline: document analysis, preprocessing (deskew, orientation, perspective,
  denoise), Table Transformer detection and structure recognition, native-text / Tesseract / PaddleOCR
  OCR, cell reconstruction with spans and type inference, validation flags, and six export formats.
- FastAPI service with versioned API, PostgreSQL/SQLite persistence (Alembic), Celery/thread/inline job
  execution, rate limiting and upload hardening.
- React dashboard: overview, upload, split-screen viewer with synchronised selection, table editor
  (undo/redo, merge/split, header rows, review queue, compare original), model lab, history, export preview.
- Evaluation framework (P/R/F1, IoU, AP/mAP, TEDS, GriTS, CER/WER, cell accuracy, latency, memory),
  synthetic document generator with exact ground truth, document-level splits with leakage checks.
- Fine-tuning scripts, ONNX export with parity check, dataset downloader, Docker Compose stack, CI.

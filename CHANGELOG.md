# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-15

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

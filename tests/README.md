# Tests

The test suites live next to the code they cover; this directory is the index.

| Suite | Location | Run | Notes |
|---|---|---|---|
| ML library | `ml/tests/` | `make test-backend` | metrics (incl. reference fixtures), preprocessing, reconstruction, export, OCR engines, pipeline |
| Backend API and jobs | `backend/tests/` | `make test-backend` | SQLite, inline job execution |
| Real models | `ml/tests/` (`-m model`) | `make test-models` | downloads pinned TATR weights |
| Real OCR | `ml/tests/test_ocr_engines.py` (`-m tesseract`, `-m paddle`) | see [docs/development/TESTING.md](../docs/development/TESTING.md) | needs Tesseract and/or PaddleOCR |
| Frontend unit/component | `frontend/tests/` | `make test-frontend` | Vitest, Testing Library, MSW |
| End to end | `frontend/e2e/` | `E2E_BASE_URL=http://localhost:8080 npx playwright test` | real upload, ML, edit, XLSX export against the Docker stack |
| Shared fixtures | `ml/tests/fixtures/`, `examples/` | | synthetic, redistribution-safe documents |

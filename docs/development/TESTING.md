# Testing

| What | Command | Needs |
|---|---|---|
| Fast backend + ML suite with coverage | `make test-backend` | nothing external |
| Real Table Transformer tests | `make test-models` | weights download |
| Real OCR tests (Tesseract, PaddleOCR) | see below | engines installed |
| Frontend unit tests with coverage | `make test-frontend` | |
| End to end against the running stack | `cd frontend && E2E_BASE_URL=http://localhost:8080 npx playwright test` | `docker compose up -d` |
| Lint, types | `make lint` | |

Pytest markers: `slow`, `model`, `paddle`, `tesseract`. The default fast run excludes all four. Coverage floors
are enforced in `backend/pyproject.toml` (branch coverage 85%) and `frontend/vite.config.ts` (80% statements; generated UI primitives and the PDF.js page component are excluded from the measurement).
Do not lower them.

## Real OCR tests in Docker

The `table-extraction-ai-test` image extends the backend image (Tesseract 5 with `eng`/`pol`) with PaddleOCR and the
dev dependencies. It does not touch the running stack:

```bash
docker compose build backend
docker build -f docker/test.Dockerfile -t table-extraction-ai-test .
docker run --rm -v "$PWD":/repo -v table-extraction-ai_models:/models \
  -e HOME=/models/home -e PADDLE_PDX_CACHE_HOME=/models/paddlex -w /repo \
  table-extraction-ai-test python -m pytest ml/tests/test_ocr_engines.py -c backend/pyproject.toml --rootdir=/repo
```

## Metric regression tests

`ml/tests/test_metrics_reference.py` compares TEDS and GriTS with values computed by the original reference
implementations ([METRICS.md](METRICS.md)).

## Benchmarks

```bash
make benchmark                                   # synthetic, about 15 min on CPU
python scripts/download_datasets.py fetch pubtables1m-structure-val   # 6.5 GB
python scripts/prepare_pubtables_subset.py --n 300
python benchmarks/run_real_benchmark.py          # structure + detection; add --stages ocr in the test image
python benchmarks/run_ocr_comparison.py          # Tesseract vs PaddleOCR vs native, English and Polish
python benchmarks/make_report.py                 # regenerates benchmarks/RESULTS.md
```

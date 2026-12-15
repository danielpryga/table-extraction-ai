# API guide

Base URL `http://localhost:8080/api/v1` (through nginx). Interactive OpenAPI docs: `/api/docs`; schema:
`/api/openapi.json`. Errors always use one envelope:

```json
{"error": {"code": "file_too_large", "message": "File exceeds the 25 MB limit", "details": null, "request_id": "..."}}
```

The service has **no authentication** and is bound to `127.0.0.1` by default; see
[docs/deployment/DOCKER.md](../deployment/DOCKER.md).

## Typical flow

```bash
BASE=http://localhost:8080/api/v1

# 1. upload (PDF, PNG, JPEG, TIFF) and start processing; options is optional JSON
curl -s -F file=@examples/01_bordered_simple.pdf \
     -F 'options={"ocr_engine":"auto","languages":["en"],"detector":"tatr"}' $BASE/documents
#   -> {"document": {"id": "...", ...}, "job": {"id": "...", "status": "queued", ...}}

# 2. poll the job until status is succeeded | failed | cancelled
curl -s $BASE/jobs/$JOB_ID            # status, progress, message, error_code

# 3. read the extracted tables (cells with text, confidence, spans, review flags)
curl -s $BASE/documents/$DOC_ID/tables

# 4. correct a cell (the original OCR text is kept in original_text; edits are audited)
curl -s -X PATCH -H 'Content-Type: application/json' -d '{"text":"1,234.50"}' \
     $BASE/tables/$TABLE_ID/cells/$CELL_ID
curl -s $BASE/tables/$TABLE_ID/corrections

# 5. export: xlsx | csv | json | html | md | parquet
curl -s -X POST -H 'Content-Type: application/json' -d '{"format":"xlsx"}' \
     $BASE/documents/$DOC_ID/exports -o tables.xlsx
```

Python:

```python
import time, requests
base = "http://localhost:8080/api/v1"
with open("scan.pdf", "rb") as f:
    r = requests.post(f"{base}/documents", files={"file": f}, timeout=60).json()
job = r["job"]["id"]
while (j := requests.get(f"{base}/jobs/{job}", timeout=10).json())["status"] in {"queued", "running"}:
    time.sleep(1)
tables = requests.get(f"{base}/documents/{r['document']['id']}/tables", timeout=10).json()
```

## Processing options

| Field | Default | Notes |
|---|---|---|
| `ocr_engine` | `auto` | `auto`, `native` (embedded PDF text), `tesseract`, `paddleocr` |
| `languages` | `["en"]` | subset of `en`, `pl`; include `pl` for Polish diacritics |
| `detector` | `tatr` | `tatr` (Table Transformer) or `classical` (OpenCV, ruled tables only) |
| `pages` | all | 1-based ranges such as `1-3,5` |
| `dpi` | 200 | 72-400 |
| `detection_threshold` / `structure_threshold` | 0.7 / 0.6 | model score cut-offs |
| `min_confidence` | 0.6 | cells below it are flagged for review |
| `deskew`, `detect_orientation`, `perspective`, `denoise` | true, true, false, `none` | preprocessing |

## Endpoint summary

See the table in [docs/ARCHITECTURE.md](../ARCHITECTURE.md#rest-api-prefix-apiv1-interactive-docs-at-apidocs).
Operational endpoints: `GET /health` (liveness), `GET /ready` (database and broker), `GET /models`
(available OCR engines and model revisions), `GET /stats/overview`.

## Limits and status codes

| Code | Meaning |
|---|---|
| 413 `file_too_large` | upload above `TEA_MAX_UPLOAD_MB` (default 25) |
| 415 `unsupported_media_type` | content sniffed as something other than PDF/PNG/JPEG/TIFF (the declared type is ignored) |
| 422 `invalid_document` / `invalid_options` | corrupt file, too many pages or pixels, bad options |
| 429 | rate limit (Redis-backed, per client) |

Upload limits (size, page count, image pixels) are enforced before any rendering.

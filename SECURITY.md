# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub's *Report a vulnerability*
(Security advisories) feature on this repository rather than a public issue. Include a minimal
reproduction (a synthetic file is ideal) and the version or commit.

## What the service protects against

| Area | Measure | Where tested |
|---|---|---|
| Upload validation | Type decided from file **content**, not extension or client MIME; size, page-count and pixel limits | `backend/tests/test_api_documents.py`, `ml/tests/test_documents.py` |
| Decompression bombs | Pixel budget checked from the header before decoding; DPI cap when rendering PDFs | `ml/tests/test_documents.py` |
| Malformed PDFs | Parsing errors become a 4xx / failed job with a code, never a crash | `backend/tests/test_api_documents.py` |
| Path traversal | Stored names are server-generated; paths are resolved inside the storage root | `backend/tests/test_security.py` |
| Formula injection | Cells starting with `=`, `+`, `-`, `@` (and tab/CR) are prefixed with `'` in every export format | `ml/tests/test_export.py` |
| Abuse | Per-client rate limits (stricter for uploads), job timeouts, bounded retries | `backend/tests/test_security.py`, `test_jobs_worker.py` |
| Browser | CORS allow-list, security headers (CSP, nosniff, frame deny) | `backend/tests/test_security.py`, `nginx/default.conf` |
| Containers | Non-root user, no secrets in images, `.env` ignored by git | `docker/` |
| Data handling | Documents are processed locally; nothing is sent to third-party services | by design |

## Known limits

- There is **no authentication or multi-tenancy**: the API is meant for a trusted network or to sit
  behind your own auth proxy. Do not expose it to the internet as is.
- `TEA_TRUST_PROXY_HEADERS=true` makes rate limiting trust `X-Forwarded-For`; only enable it behind a
  proxy that overwrites that header (the bundled nginx does).
- Model weights are downloaded from Hugging Face on first use; pin `revision` if you need
  reproducible supply chains.
- Scan results (bandit, pip-audit, Trivy) are recorded in `docs/SECURITY_SCANS.md` with the date and
  tool versions; they are a snapshot, not a guarantee.

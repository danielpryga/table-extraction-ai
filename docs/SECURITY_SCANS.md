# Security scan results

Point-in-time results from **2026-12-15**, run locally (Windows 11, Docker Desktop). The same tools run in CI
(`.github/workflows/security.yml`, `docker.yml`). Scanner databases change daily: re-run before relying on this page.

| Tool | Scope | Result |
|---|---|---|
| Ruff (incl. flake8-bandit `S` rules), mypy | `backend`, `ml`, `scripts`, `benchmarks` | clean |
| Bandit 1.9.4 | same scope, tests excluded | 0 medium/high issues (`-ll`, as in CI). Seeded `random` in data generators and the benchmark's local XML parse are annotated with the reason |
| pip-audit | Python packages in the backend Docker image | no known vulnerabilities; `torch`, `torchvision` (CPU wheels, not on PyPI) and the project itself cannot be audited |
| npm audit | `frontend` (production and all dependencies) | 0 vulnerabilities |
| Trivy image scan, HIGH/CRITICAL, fixable only | backend image | 0 OS findings; 1 Python finding, a false positive (below) |
| Trivy image scan, HIGH/CRITICAL, fixable only | frontend (nginx-unprivileged) image | 0 after `apk upgrade` in the Dockerfile (before it: fixable `libtiff` and `zlib` CVEs) |
| Trivy filesystem scan (secrets, misconfiguration, dependencies) | tracked files of the repository | 0 secrets, 0 dependency vulnerabilities, 1 note: `docker/test.Dockerfile` builds `FROM` the local `:latest` backend image (local test image, never published) |
| Gitleaks | full git history (16 commits at scan time) | no leaks found |

## setuptools CVE-2025-47273 (resolved as a false positive)

* **Package and version:** `setuptools 70.3.0`, reported by Trivy under the "Python" target of the backend image.
* **Layer:** the final `pip` installation (`/usr/local/lib/python3.12/site-packages/pip`), not an installed setuptools.
* **Evidence:** setuptools is not installed (`pip list`, `import setuptools` fails, no setuptools files on disk). Trivy reads
  `pip/_vendor/bom.cdx.json`, pip's bundled SBOM, which names the vendored `pkg_resources` source as setuptools 70.3.0
  (`pip/_vendor/vendor.txt`).
* **Why it is not exploitable:** the CVE is a path traversal in `setuptools.package_index.PackageIndex`. The vendored
  `pkg_resources` contains no `PackageIndex` and no `easy_install` (grep finds none), and nothing in the app calls them.
* **Why it cannot be upgraded away:** pip 26.3.1 is current and ships this vendor list. The build already runs
  `pip install --upgrade pip` and removes setuptools and wheel.
* **Handling:** listed in `.trivyignore` with this justification so the scanner keeps passing for everything else; remove the
  entry when a pip release vendors setuptools >= 78.1.1.

## Unfixed operating-system CVEs (accepted)

An unfiltered Trivy run reports about 80 HIGH/CRITICAL Debian 13 findings (util-linux, libxml2, libexpat, libsqlite3, tesseract,
curl and others) that have **no fixed version in Debian yet**. They are excluded by `ignore-unfixed` and cannot be patched by
rebuilding. The image runs as a non-root user, only the nginx container is published (on `127.0.0.1`), and none of these
libraries parse network input directly, except libtiff/libxml2/Tesseract on user-uploaded documents. That is a real residual
risk for a deployment exposed to untrusted users: see "Accepted limitations".

## Runtime controls checked

| Control | Evidence |
|---|---|
| Content-based type check, spoofed `.pdf` rejected | live: text file sent as `application/pdf` returned HTTP 415; test `test_security.py` |
| Upload size (50 MB default), page (100) and pixel (40 MP) limits, decompression bomb | `test_security.py`, `ml/tests/test_documents.py`; limits applied before rendering |
| Path traversal | live: upload named `../../etc/passwd.pdf` is stored as `passwd.pdf` under a generated name |
| Formula injection in CSV/XLSX | `ml/tests/test_export.py` (payloads `=`, `+`, `-`, `@`, tab, CR) and the validated e2e workbook has no live formulas |
| Rate limiting (30 uploads/min, 300 requests/min per client; Redis-backed in Compose) | `test_security.py` (429 with `Retry-After`) |
| Containers | backend runs as uid 10001; frontend is `nginx-unprivileged`; memory and CPU limits and log rotation in Compose |
| Network exposure | only the frontend publishes a port, on `127.0.0.1:8080`; PostgreSQL and Redis are not published (`docker ps`) |
| Secrets | `POSTGRES_PASSWORD` must be set in an untracked `.env`; Gitleaks and Trivy found none in the repository or history |
| Temp files | uploads and renders live under the storage volume; deleting a document through the API is tested; cleanup of orphaned files after a crash is not separately verified |

## Release blockers

None open at the time of the scan.

## Accepted limitations

1. **No authentication or authorisation.** The app is meant for a trusted machine. The port is bound to localhost by default;
   exposing it (`TEA_BIND_ADDRESS=0.0.0.0`) requires your own authenticating reverse proxy.
2. Unfixed Debian CVEs in image libraries (above), relevant mainly if untrusted users upload documents.
3. PyTorch CPU wheels and model weights are not covered by dependency scanners.
4. Uploaded documents are parsed by PDFium, Pillow, OpenCV and Tesseract; a parser vulnerability would be exploitable with a malicious
   file. Limits and non-root execution reduce, but do not remove, that risk.
5. The test Docker image and the benchmark scripts are development tools, not part of the deployment.

Not covered by these scans: logic flaws and anything outside the repository.

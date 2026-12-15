# Security scan results

Snapshot taken on **2026-12-15** on the development machine (Windows 11, Docker Desktop). These are
point-in-time results; the same tools run in CI (`.github/workflows/security.yml`), but **CI has not been executed yet**
because the repository has not been pushed anywhere.

| Tool | Scope | Result |
|---|---|---|
| Ruff (incl. flake8-bandit `S` rules) | `backend`, `ml`, `scripts`, `benchmarks` | clean |
| mypy | `backend/app`, `ml` (84 files) | clean |
| Bandit 1.9.4 | same scope, tests excluded | 0 issues. Earlier run: 3 x B615 (Hugging Face downloads without a pinned revision) fixed by pinning commit hashes; 3 x B311 (`random` for seeded synthetic data) annotated `nosec` with the reason. |
| pip-audit | Python packages installed in the backend Docker image | **First run found real advisories**: `filelock 4.2.4` (30), `pip 25.0.1` (12), `setuptools 78.1.0` (5). Fixed by requiring `filelock>=4.3.0`, upgrading pip/setuptools in the build and uninstalling setuptools afterwards. Re-run: *No known vulnerabilities found*. `torch`/`torchvision` (CPU wheels from the PyTorch index) are not on PyPI and could not be audited. |
| npm audit (`--omit=dev`) | frontend runtime dependencies | 0 vulnerabilities |
| Trivy (`aquasec/trivy`, HIGH/CRITICAL, unfixed ignored) | backend image | **First run**: Debian packages `openssl`, `libssl3t64`, `openssl-provider-legacy`, `libzstd1` and others had fixes available. Fixed with `apt-get upgrade` in the build. Re-run: Debian layer 0 findings. **One remaining finding**: `setuptools 70.3.0` (CVE-2025-47273, HIGH) reported under the generic "Python" target. I could not locate a file for it in the final image (`find`/`grep` found no setuptools metadata), so I could not confirm whether it is a leftover layer record or a false positive; it is listed here rather than hidden. |
| Trivy | frontend (nginx) image, repository filesystem (secrets/misconfiguration) | **not run** |

What these scans do *not* cover: logic flaws, the missing authentication layer (see `SECURITY.md`),
and vulnerabilities in model weights or the PyTorch CPU wheels.

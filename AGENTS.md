# Agent guide

This file follows the [AGENTS.md](https://agents.md) convention. The authoritative notes for coding agents
are in [CLAUDE.md](CLAUDE.md); the summary:

- Setup: `make install`. Checks before finishing: `make lint test`.
- Backend/ML code is typed (mypy), formatted with ruff; the frontend uses ESLint, Prettier and `tsc`.
- Tests: `ml/tests`, `backend/tests`, `frontend/tests`, `frontend/e2e` (see [tests/README.md](tests/README.md)).
  Tests that need model weights, PaddleOCR or Tesseract are marked `model`, `paddle`, `tesseract` and are
  excluded from the default fast run.
- Do not commit secrets, weights, datasets, or generated caches. Do not weaken tests or coverage thresholds.
- Report measured results only; label synthetic vs real data.
- Deployment: `docker compose up -d --build`; never use destructive Docker commands (`down -v`, prunes)
  on a stack holding user data.

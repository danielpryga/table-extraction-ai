# Contributing

Thanks for helping. This project values **verifiable claims**: every number in the docs must come from a
committed result file, and CI badges must point to workflows that really run.

## Setup

```bash
python -m venv backend/.venv && backend/.venv/bin/pip install -e "backend[dev,synthetic,onnx]" \
    --extra-index-url https://download.pytorch.org/whl/cpu      # Windows: backend\.venv\Scripts\
cd frontend && npm ci
```

`make help` lists the common tasks.

## Checks before a pull request

```bash
make lint          # ruff + mypy (backend/ml), eslint + prettier + tsc (frontend)
make test          # fast tests (no model downloads)
make test-models   # real Table Transformer / training smoke / ONNX parity (downloads weights)
```

- Backend/ML: type hints, `ruff format`, tests for new behaviour. Prefer small pure functions.
- Frontend: no `any` outside generated-JSON types, accessible names on controls, tests with
  Testing Library (query by role/label, not by class).
- New metrics need a hand-computed test. New experiments must write to `benchmarks/results/*.json`
  and the report must be regenerated with `python benchmarks/make_report.py`.
- Do not commit model weights, datasets, `.env`, or private documents. Use `scripts/generate_examples.py`.

## Commits

Imperative, scoped messages (`backend: reject empty uploads`). One logical change per commit.

.PHONY: help install lint test test-models test-backend test-frontend e2e e2e-xlsx demo up down benchmark report examples screenshots
PY ?= backend/.venv/bin/python
ifeq ($(OS),Windows_NT)
PY = backend/.venv/Scripts/python.exe
endif

help:            ## list tasks
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

install:         ## install backend (CPU torch) and frontend dependencies
	$(PY) -m pip install -e "backend[dev,synthetic,onnx]" --extra-index-url https://download.pytorch.org/whl/cpu
	cd frontend && npm ci

lint:            ## ruff, mypy, eslint, prettier, tsc
	cd backend && ../$(PY) -m ruff check . ../ml ../scripts ../benchmarks
	cd backend && ../$(PY) -m ruff format --check . ../ml ../scripts ../benchmarks
	cd backend && ../$(PY) -m mypy app ../ml
	cd frontend && npm run typecheck && npm run lint && npm run format:check

test-backend:    ## fast backend + ml tests with coverage (no model downloads)
	cd backend && ../$(PY) -m pytest -m "not model and not paddle and not tesseract and not slow" --cov

test-models:     ## real-model tests (downloads weights)
	cd backend && ../$(PY) -m pytest -m "model" -q

test-frontend:   ## vitest with coverage
	cd frontend && npm run test:coverage

test: test-backend test-frontend

e2e:             ## Playwright against locally started servers
	cd frontend && npm run e2e

e2e-xlsx:        ## validate the XLSX saved by the e2e run
	$(PY) scripts/validate_xlsx.py frontend/test-results/export.xlsx --expect E2E-EDIT

demo:            ## record docs/demo from the running stack (needs ffmpeg)
	cd frontend && E2E_BASE_URL=http://localhost:8080 npm run demo
	sh scripts/make_demo_gif.sh

up:              ## start the Docker stack on http://localhost:8080
	test -f .env || (cp .env.example .env && echo "created .env: set POSTGRES_PASSWORD" && exit 1)
	docker compose up -d --build --wait

down:
	docker compose down

benchmark:       ## full synthetic benchmark (about 15 min on a desktop CPU)
	PYTHONPATH=. $(PY) benchmarks/run_benchmarks.py
	$(PY) benchmarks/make_report.py

report:          ## regenerate benchmarks/RESULTS.md from the JSON
	$(PY) benchmarks/make_report.py

examples:        ## regenerate examples/ with ground truth
	PYTHONPATH=. $(PY) scripts/generate_examples.py

screenshots:     ## capture docs/screenshots from the running stack
	cd frontend && E2E_BASE_URL=http://localhost:8080 npm run screenshots

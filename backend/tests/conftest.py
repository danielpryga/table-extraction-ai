from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Settings are read once (lru_cache): configure the environment before importing the app.
_TMP = Path(tempfile.mkdtemp(prefix="tea-tests-"))
os.environ.update({
    "TEA_ENV": "test",
    "TEA_DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "TEA_STORAGE_DIR": str(_TMP / "storage"),
    "TEA_JOB_EXECUTION": "inline",
    "TEA_LOG_JSON": "false",
    "TEA_RATE_LIMIT_DEFAULT": "1000/minute",
    "TEA_RATE_LIMIT_UPLOAD": "1000/minute",
    "TEA_BENCHMARKS_DIR": str(_TMP / "benchmarks"),
    "TEA_TRAINING_RUNS_DIR": str(_TMP / "runs"),
    "TEA_JOB_MAX_RETRIES": "1",
})  # fmt: skip

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import models  # noqa: E402, F401
from app.db.base import Base  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services import pipeline_factory  # noqa: E402
from ml.datasets.synthetic import SynthConfig, generate_document  # noqa: E402
from ml.pipeline import PipelineConfig, TableExtractionPipeline  # noqa: E402
from ml.tests.helpers import GTDetector, GTRecognizer  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_state():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    yield


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture
def db():
    with get_sessionmaker()() as s:
        yield s


@pytest.fixture(scope="session")
def doc_en():
    return generate_document(SynthConfig(language="en", border_style="full", multilevel_header=False,
                                         row_groups=False, font_style="sans"), seed=101)  # fmt: skip


@pytest.fixture(scope="session")
def doc_pl():
    return generate_document(SynthConfig(language="pl", border_style="full", multilevel_header=True,
                                         font_style="sans"), seed=3)  # fmt: skip


class _NoOCR:
    """Deterministic stand-in for an OCR engine (scanned/image inputs): recognises nothing."""

    name, word_level = "fake", True

    def recognize(self, image, languages):
        return []


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the model-backed pipeline with ground-truth detector/recogniser for a given document."""
    state = {"doc": None, "calls": 0, "fail_times": 0}

    def build(options, n_pages=None):
        state["calls"] += 1
        if state["calls"] <= state["fail_times"]:
            raise RuntimeError("transient failure")
        doc = state["doc"]
        cfg = PipelineConfig(languages=list(options.get("languages", ["en"])))
        return TableExtractionPipeline(cfg, GTDetector(doc), GTRecognizer(doc), ocr=_NoOCR())

    monkeypatch.setattr(pipeline_factory, "build_pipeline", build)
    return state


@pytest.fixture
def processed(client, fake_models, doc_pl):
    """A document uploaded and processed with the fake models. Returns (document_id, job_id)."""
    fake_models["doc"] = doc_pl
    r = client.post(
        "/api/v1/documents", files={"file": ("report.pdf", doc_pl.pdf_bytes, "application/pdf")}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    return body["document"]["id"], body["job"]["id"]

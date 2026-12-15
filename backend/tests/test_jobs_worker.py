"""Job lifecycle: failure codes, retries, cancellation, reprocessing, idempotency."""

from sqlalchemy import func, select

from app.db import models as m
from app.services.processing import error_code_for, is_permanent, run_job

API = "/api/v1"


def _upload(client, pdf: bytes, name="d.pdf"):
    r = client.post(f"{API}/documents", files={"file": (name, pdf, "application/pdf")})
    assert r.status_code == 201
    return r.json()["document"]["id"], r.json()["job"]["id"]


def test_transient_failure_is_retried_then_succeeds(client, fake_models, doc_en):
    fake_models.update(doc=doc_en, fail_times=1)  # TEA_JOB_MAX_RETRIES=1 -> two attempts
    _, job_id = _upload(client, doc_en.pdf_bytes)
    job = client.get(f"{API}/jobs/{job_id}").json()
    assert job["status"] == "succeeded" and job["attempts"] == 2


def test_retries_exhausted_marks_failed_with_code(client, fake_models, doc_en):
    fake_models.update(doc=doc_en, fail_times=99)
    _, job_id = _upload(client, doc_en.pdf_bytes)
    job = client.get(f"{API}/jobs/{job_id}").json()
    assert (
        job["status"] == "failed"
        and job["error_code"] == "processing_error"
        and job["attempts"] == 2
    )
    assert "transient failure" in job["error"]


def test_permanent_errors_are_not_retried(client, monkeypatch, doc_en):
    from app.services import pipeline_factory

    def boom(options, n_pages=None):
        from ml.ocr import OCRUnavailableError

        raise OCRUnavailableError("no engine installed")

    monkeypatch.setattr(pipeline_factory, "build_pipeline", boom)
    _, job_id = _upload(client, doc_en.pdf_bytes)
    job = client.get(f"{API}/jobs/{job_id}").json()
    assert (job["status"], job["error_code"], job["attempts"]) == ("failed", "ocr_unavailable", 1)


def test_failed_job_leaves_no_partial_results(client, fake_models, doc_en, db):
    fake_models.update(doc=doc_en, fail_times=99)
    _upload(client, doc_en.pdf_bytes)
    assert db.scalar(select(func.count(m.DetectedTable.id))) == 0
    assert db.scalar(select(func.count(m.DocumentPage.id))) == 0


def test_cancel_queued_job_never_runs(client, monkeypatch, doc_en, db):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "job_execution", "thread")  # make submit a no-op below
    from app.services import dispatch

    monkeypatch.setattr(
        dispatch, "_get_pool", lambda: type("P", (), {"submit": lambda *a, **k: None})()
    )
    _, job_id = _upload(client, doc_en.pdf_bytes)
    assert client.get(f"{API}/jobs/{job_id}").json()["status"] == "queued"
    r = client.post(f"{API}/jobs/{job_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert run_job(job_id) == "cancelled", "a worker that picks up a cancelled job must skip it"
    assert db.scalar(select(func.count(m.DetectedTable.id))) == 0


def test_cancel_running_job_is_honoured_between_tables(client, fake_models, doc_en, monkeypatch):
    """The pipeline polls the DB flag; flip it from inside the detector to simulate a user click."""
    from app.db.session import get_sessionmaker
    from app.services import pipeline_factory
    from ml.pipeline import PipelineConfig, TableExtractionPipeline
    from ml.tests.helpers import GTDetector, GTRecognizer

    class CancellingDetector(GTDetector):
        def detect(self, image):
            with get_sessionmaker()() as s:
                for j in s.scalars(select(m.ProcessingJob)):
                    j.cancel_requested = True
                s.commit()
            return super().detect(image)

    monkeypatch.setattr(
        pipeline_factory,
        "build_pipeline",
        lambda o, n=None: TableExtractionPipeline(
            PipelineConfig(), CancellingDetector(doc_en), GTRecognizer(doc_en)
        ),
    )
    _, job_id = _upload(client, doc_en.pdf_bytes)
    job = client.get(f"{API}/jobs/{job_id}").json()
    assert job["status"] == "cancelled"
    assert client.get(f"{API}/documents/{_}/tables").json() == []


def test_cannot_cancel_finished_job(client, processed):
    _, job_id = processed
    r = client.post(f"{API}/jobs/{job_id}/cancel")
    assert r.status_code == 409 and r.json()["error"]["code"] == "job_finished"


def test_reprocess_creates_new_job_linked_to_old(client, processed):
    doc_id, job_id = processed
    r = client.post(f"{API}/jobs/{job_id}/reprocess", json={"languages": ["pl"], "dpi": 150})
    assert r.status_code == 201
    new = r.json()
    assert (
        new["reprocess_of"] == job_id
        and new["config"]["dpi"] == 150
        and new["status"] == "succeeded"
    )
    assert len(client.get(f"{API}/documents/{doc_id}").json()["jobs"]) == 2
    tables = client.get(f"{API}/documents/{doc_id}/tables").json()
    assert len(tables) == 1 and tables[0]["job_id"] == new["id"], (
        "tables come from the latest successful job"
    )


def test_run_job_is_idempotent(client, processed, db):
    _, job_id = processed
    before = db.scalar(select(func.count(m.TableCell.id)))
    assert run_job(job_id) == "succeeded"
    db.expire_all()
    assert db.scalar(select(func.count(m.TableCell.id))) == before, (
        "re-running must replace, not duplicate"
    )


def test_error_classification():
    from ml.documents import DocumentError, UnsupportedDocumentError

    assert is_permanent(DocumentError("x")) and is_permanent(UnsupportedDocumentError("x"))
    assert not is_permanent(RuntimeError("x"))
    assert error_code_for(UnsupportedDocumentError("x")) == "unsupported_document"
    assert error_code_for(TimeoutError()) == "timeout"

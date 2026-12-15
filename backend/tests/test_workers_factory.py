"""Celery task, thread dispatch and pipeline-factory wiring."""

import time

import pytest
from sqlalchemy import select

from app.db import models as m
from app.services import dispatch, pipeline_factory

API = "/api/v1"


def test_pipeline_factory_maps_options_to_config():
    p = pipeline_factory.build_pipeline({"languages": ["pl"], "pages": "1-2", "dpi": 150, "denoise": "median",
                                         "detector": "classical", "deskew": False}, n_pages=5)  # fmt: skip
    c = p.config
    assert (
        c.languages == ["pl"] and c.pages == [0, 1] and c.dpi == 150 and c.detector == "classical"
    )
    assert c.preprocess.denoise == "median" and c.preprocess.deskew is False
    assert c.limits.max_pages > 0
    with pytest.raises(ValueError):
        pipeline_factory.build_pipeline({"pages": "9"}, n_pages=2)


def test_model_version_label():
    assert pipeline_factory.model_version_label({"detector": "classical"}) == "opencv-classical-v1"
    assert "table-transformer-detection" in pipeline_factory.model_version_label({})


def test_celery_task_runs_job_eagerly(client, fake_models, doc_en, monkeypatch, db):
    from app.core.config import get_settings
    from app.workers.celery_app import celery_app
    from app.workers.tasks import process_job

    fake_models["doc"] = doc_en
    monkeypatch.setattr(get_settings(), "job_execution", "thread")
    monkeypatch.setattr(
        dispatch, "_get_pool", lambda: type("P", (), {"submit": lambda *a, **k: None})()
    )
    r = client.post(
        f"{API}/documents", files={"file": ("a.pdf", doc_en.pdf_bytes, "application/pdf")}
    )
    job_id = r.json()["job"]["id"]
    assert r.json()["job"]["status"] == "queued"
    celery_app.conf.task_always_eager = True
    try:
        assert process_job.apply(args=[job_id]).get() == "succeeded"
    finally:
        celery_app.conf.task_always_eager = False
    assert client.get(f"{API}/jobs/{job_id}").json()["status"] == "succeeded"


def test_celery_is_configured_for_long_ml_jobs():
    from app.workers.celery_app import celery_app

    assert celery_app.conf.task_acks_late and celery_app.conf.worker_prefetch_multiplier == 1
    assert celery_app.conf.task_soft_time_limit < celery_app.conf.task_time_limit


def test_thread_mode_processes_in_background(client, fake_models, doc_en, monkeypatch):
    from app.core.config import get_settings

    fake_models["doc"] = doc_en
    monkeypatch.setattr(get_settings(), "job_execution", "thread")
    monkeypatch.setattr(dispatch, "_pool", None)
    r = client.post(
        f"{API}/documents", files={"file": ("a.pdf", doc_en.pdf_bytes, "application/pdf")}
    )
    job_id = r.json()["job"]["id"]
    for _ in range(100):
        if client.get(f"{API}/jobs/{job_id}").json()["status"] == "succeeded":
            break
        time.sleep(0.1)
    assert client.get(f"{API}/jobs/{job_id}").json()["status"] == "succeeded"
    dispatch._pool.shutdown(wait=True)
    monkeypatch.setattr(dispatch, "_pool", None)


def test_celery_mode_enqueues_without_running(client, fake_models, doc_en, monkeypatch, db):
    from app.core.config import get_settings
    from app.workers import tasks

    fake_models["doc"] = doc_en
    sent = []
    monkeypatch.setattr(get_settings(), "job_execution", "celery")
    monkeypatch.setattr(tasks.process_job, "delay", lambda job_id: sent.append(job_id))
    r = client.post(
        f"{API}/documents", files={"file": ("a.pdf", doc_en.pdf_bytes, "application/pdf")}
    )
    assert sent == [r.json()["job"]["id"]] and r.json()["job"]["status"] == "queued"
    assert db.scalars(select(m.DetectedTable)).all() == []

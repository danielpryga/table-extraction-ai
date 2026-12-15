import json

API = "/api/v1"


def test_health_and_ready(client):
    assert client.get(f"{API}/health").json() == {"status": "ok"}
    r = client.get(f"{API}/ready").json()
    assert (
        r["status"] == "ready"
        and r["checks"]["database"] == "ok"
        and r["checks"]["storage"] == "ok"
    )


def test_ready_fails_when_database_down(client, monkeypatch):
    from app.db import session

    def broken():
        raise RuntimeError("db down")
        yield

    from app.main import create_app

    app = create_app()
    app.dependency_overrides[session.get_db] = broken
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as c:
        assert c.get(f"{API}/ready").status_code in (500, 503)


def test_openapi_is_published_and_versioned(client):
    spec = client.get("/api/openapi.json").json()
    paths = spec["paths"]
    for p in ("/api/v1/documents", "/api/v1/jobs/{job_id}/cancel", "/api/v1/tables/{table_id}",
              "/api/v1/documents/{doc_id}/exports", "/api/v1/models", "/api/v1/benchmarks", "/api/v1/ready"):  # fmt: skip
        assert p in paths, p
    assert client.get("/api/docs").status_code == 200


def test_stats_overview_empty_has_no_fabricated_values(client):
    s = client.get(f"{API}/stats/overview").json()
    assert s["documents"] == 0 and s["tables"] == 0
    assert (
        s["success_rate"] is None
        and s["avg_processing_s"] is None
        and s["avg_ocr_confidence"] is None
    )


def test_stats_overview_reflects_processed_documents(client, processed):
    s = client.get(f"{API}/stats/overview").json()
    assert s["documents"] == 1 and s["tables"] == 1 and s["success_rate"] == 1.0
    assert s["avg_processing_s"] > 0 and 0 < s["avg_ocr_confidence"] <= 1
    assert s["document_kinds"] == {"native_pdf": 1} and s["history"][0]["succeeded"] == 1
    assert s["model_stats"][0]["jobs"] == 1


def test_models_endpoint_lists_licenses_without_metrics(client):
    models = client.get(f"{API}/models").json()
    ids = {m["id"] for m in models}
    assert "microsoft/table-transformer-detection" in ids and "native" in ids
    assert all("license" in m for m in models)
    assert not any("accuracy" in m or "f1" in m for m in models), (
        "no performance claims in static model info"
    )


def test_benchmarks_empty_then_reads_real_files(client, tmp_path):
    from app.core.config import get_settings

    d = get_settings().benchmarks_dir
    assert client.get(f"{API}/benchmarks").json() == []
    d.mkdir(parents=True, exist_ok=True)
    (d / "run1.json").write_text(json.dumps({"name": "x", "results": {"f1": 0.5}}))
    (d / "broken.json").write_text("{not json")
    runs = client.get(f"{API}/benchmarks").json()
    assert [r["id"] for r in runs] == ["run1"] and runs[0]["results"]["f1"] == 0.5


def test_alembic_migrations_match_models(tmp_path, monkeypatch):
    """Migrations must produce exactly the schema the ORM expects (no drift), and be reversible."""
    import subprocess
    import sys

    env = {**__import__("os").environ, "TEA_DATABASE_URL": f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
           "PYTHONPATH": ".:.."}  # fmt: skip

    def run(*a):
        return subprocess.run(
            [sys.executable, "-m", "alembic", *a], env=env, capture_output=True, text=True
        )

    assert run("upgrade", "head").returncode == 0
    check = run("check")
    assert check.returncode == 0, check.stderr
    assert run("downgrade", "base").returncode == 0


def test_training_runs_empty_then_reads_real_logs(client):
    from app.core.config import get_settings

    d = get_settings().training_runs_dir
    assert client.get(f"{API}/training/runs").json() == []
    (d / "r1").mkdir(parents=True)
    (d / "r1" / "meta.json").write_text(json.dumps({"task": "structure"}))
    (d / "r1" / "metrics.jsonl").write_text(
        '{"epoch": 1, "train_loss": 1.0, "val_loss": 1.1}\n\n{"note": "no epoch"}\n'
    )
    (d / "bad").mkdir()
    (d / "bad" / "metrics.jsonl").write_text("{broken")
    (d / "empty").mkdir()
    runs = client.get(f"{API}/training/runs").json()
    assert [r["id"] for r in runs] == ["r1"]
    assert runs[0]["task"] == "structure" and runs[0]["metrics"] == [
        {"epoch": 1, "train_loss": 1.0, "val_loss": 1.1}
    ]

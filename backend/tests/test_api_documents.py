"""Upload -> process -> retrieve through the real API with an in-process job runner."""

import io

from PIL import Image

API = "/api/v1"


def test_upload_pdf_runs_job_and_returns_tables(client, processed):
    doc_id, job_id = processed
    job = client.get(f"{API}/jobs/{job_id}").json()
    assert job["status"] == "succeeded" and job["progress"] == 1.0 and job["duration_s"] > 0
    assert job["model_version"] and job["filename"] == "report.pdf"
    doc = client.get(f"{API}/documents/{doc_id}").json()
    assert doc["kind"] == "native_pdf" and doc["n_pages"] == 1 and len(doc["pages"]) == 1
    assert doc["pages"][0]["has_text_layer"] is True and doc["pages"][0]["ocr_engine"] == "native"
    tables = client.get(f"{API}/documents/{doc_id}/tables").json()
    assert len(tables) == 1 and tables[0]["header_rows"] == 2 and tables[0]["n_cols"] == 4
    full = client.get(f"{API}/tables/{tables[0]['id']}").json()
    assert len(full["cells"]) > 20 and any(c["col_span"] > 1 for c in full["cells"])
    assert all(0.0 <= c["confidence"] <= 1.0 for c in full["cells"])


def test_page_image_words_and_original_download(client, processed, doc_pl):
    doc_id, _ = processed
    img = client.get(f"{API}/documents/{doc_id}/pages/0/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(img.content)).size[0] > 500
    words = client.get(f"{API}/documents/{doc_id}/pages/0/words").json()
    assert words == [] or all({"text", "bbox", "confidence"} <= w.keys() for w in words)
    orig = client.get(f"{API}/documents/{doc_id}/file")
    assert orig.content == doc_pl.pdf_bytes, "the original upload must be preserved byte-for-byte"
    assert client.get(f"{API}/documents/{doc_id}/pages/9/image").status_code == 404


def test_upload_image_png(client, fake_models, doc_en):
    fake_models["doc"] = doc_en
    buf = io.BytesIO()
    doc_en.image.save(buf, "PNG")
    r = client.post(f"{API}/documents", files={"file": ("scan.png", buf.getvalue(), "image/png")})
    assert r.status_code == 201
    assert r.json()["document"]["kind"] == "image"
    doc = client.get(f"{API}/documents/{r.json()['document']['id']}").json()
    assert r.json()["job"]["status"] == "succeeded"
    assert doc["pages"][0]["has_text_layer"] is False and doc["pages"][0]["ocr_engine"] == "fake"


def test_list_search_and_delete_document(client, processed):
    doc_id, _ = processed
    assert client.get(f"{API}/documents?q=report").json()["total"] == 1
    assert client.get(f"{API}/documents?q=nomatch").json()["total"] == 0
    assert client.delete(f"{API}/documents/{doc_id}").status_code == 204
    assert client.get(f"{API}/documents/{doc_id}").status_code == 404
    assert client.get(f"{API}/jobs").json()["total"] == 0, (
        "deleting a document cascades to its jobs"
    )


def test_options_are_validated(client, doc_en):
    f = {"file": ("a.pdf", doc_en.pdf_bytes, "application/pdf")}
    for bad in ('{"languages": ["de"]}', '{"pages": "abc"}', '{"dpi": 5}', "not json"):
        r = client.post(f"{API}/documents", files=f, data={"options": bad})
        assert r.status_code == 422 and r.json()["error"]["code"] in (
            "invalid_options",
            "validation_error",
        )
    r = client.post(f"{API}/documents", files=f, data={"options": '{"pages": "5"}'})
    assert r.status_code == 422 and "beyond the document" in r.json()["error"]["message"]


def test_missing_resources_use_error_envelope(client):
    for url in ("/documents/x", "/jobs/x", "/tables/x", "/documents/x/tables"):
        r = client.get(API + url)
        body = r.json()
        assert r.status_code == 404 and set(body["error"]) == {
            "code",
            "message",
            "details",
            "request_id",
        }


def test_job_listing_filters_sorting_and_pagination(client, fake_models, doc_en):
    fake_models["doc"] = doc_en
    for name in ("alpha.pdf", "beta.pdf", "gamma.pdf"):
        client.post(f"{API}/documents", files={"file": (name, doc_en.pdf_bytes, "application/pdf")})
    page = client.get(f"{API}/jobs?limit=2&sort=created_at&desc=false").json()
    assert page["total"] == 3 and [j["filename"] for j in page["items"]] == [
        "alpha.pdf",
        "beta.pdf",
    ]
    assert client.get(f"{API}/jobs?q=gam").json()["total"] == 1
    assert client.get(f"{API}/jobs?status=failed").json()["total"] == 0
    assert all(j["n_tables"] == 1 for j in page["items"])


def test_job_metrics_recorded(client, processed):
    _, job_id = processed
    m = client.get(f"{API}/jobs/{job_id}/metrics").json()
    assert m["total_s"] > 0 and m["peak_rss_mb"] > 0 and "p0.detect_s" in m

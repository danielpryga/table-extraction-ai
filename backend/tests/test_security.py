"""Hostile input: file validation, limits, traversal, headers, rate limiting."""

import io
import re
import zipfile

import pytest
from PIL import Image

from app.core.security import resolve_within, safe_filename
from app.services.storage import Storage

API = "/api/v1"


def _post(client, name, data, ctype="application/octet-stream", **kw):
    return client.post(f"{API}/documents", files={"file": (name, data, ctype)}, **kw)


@pytest.mark.parametrize(
    "name",
    ["../../etc/passwd", "..\\..\\windows\\system32\\x.pdf", "a/b/c.pdf", "CON.pdf", "", "....pdf"],
)
def test_safe_filename_strips_paths_and_reserved_names(name):
    out = safe_filename(name)
    assert "/" not in out and "\\" not in out and ".." not in out and out not in {"CON", "CON.pdf"}


def test_safe_filename_unicode_and_length():
    assert safe_filename("Rapórt żółć.pdf") == "Raport z.pdf" or safe_filename(
        "Rapórt żółć.pdf"
    ).endswith(".pdf")
    assert len(safe_filename("a" * 500 + ".pdf")) <= 120


def test_resolve_within_blocks_escape(tmp_path):
    assert resolve_within(tmp_path, "uploads", "x.pdf").is_relative_to(tmp_path.resolve())
    for parts in (("..", "x"), ("uploads", "..", "..", "x"), ("/etc/passwd",), ("C:\\Windows",)):
        with pytest.raises(ValueError):
            resolve_within(tmp_path, *parts)


def test_storage_never_uses_client_filename(client, fake_models, doc_en):
    fake_models["doc"] = doc_en
    r = _post(client, "../../evil.pdf", doc_en.pdf_bytes, "application/pdf")
    assert r.status_code == 201 and ".." not in r.json()["document"]["filename"]
    import os

    stored = os.listdir(Storage().root / "uploads")
    assert stored and all(re.fullmatch(r"[0-9a-f]{32}\.(pdf|png|jpg|tif)", n) for n in stored)


@pytest.mark.parametrize(("name", "data"), [
    ("x.pdf", b"<html><script>alert(1)</script></html>"),
    ("x.png", b"MZ\x90\x00 this is an exe"),
    ("x.pdf", b"PK\x03\x04" + b"\x00" * 50),
    ("x.svg", b"<svg xmlns='http://www.w3.org/2000/svg'><script>1</script></svg>"),
    ("x.txt", b"hello"),
])  # fmt: skip
def test_wrong_content_is_rejected_regardless_of_extension_or_claimed_mime(client, name, data):
    r = _post(client, name, data, "application/pdf")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"


def test_zip_bomb_container_is_not_accepted(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.pdf", b"0" * 5_000_000)
    assert _post(client, "bomb.pdf", buf.getvalue(), "application/pdf").status_code == 415


@pytest.mark.parametrize(
    "data",
    [b"%PDF-1.7\n%%EOF", b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer<<>>", b"%PDF-" + b"A" * 2000],
)
def test_malformed_pdf_returns_422_not_500(client, data):
    r = _post(client, "bad.pdf", data, "application/pdf")
    assert r.status_code in (415, 422) and r.json()["error"]["code"] in (
        "invalid_document",
        "unsupported_media_type",
    )


def test_empty_file_rejected(client):
    assert _post(client, "e.pdf", b"", "application/pdf").status_code in (415, 422)


def test_oversized_upload_rejected_with_413(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    r = _post(client, "big.pdf", b"%PDF-1.7\n" + b"0" * (1024 * 1024 + 10), "application/pdf")
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"


def test_pixel_bomb_image_rejected(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_image_pixels", 1_000_000)
    b = io.BytesIO()
    Image.new("L", (3000, 3000), 255).save(b, "PNG")
    r = _post(client, "bomb.png", b.getvalue(), "image/png")
    assert r.status_code == 422 and "pixel limit" in r.json()["error"]["message"]


def test_page_limit_enforced(client, monkeypatch):
    from reportlab.pdfgen import canvas

    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_pages", 2)
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for _ in range(3):
        c.drawString(50, 700, "x")
        c.showPage()
    c.save()
    r = _post(client, "long.pdf", buf.getvalue(), "application/pdf")
    assert r.status_code == 422 and "limit is 2" in r.json()["error"]["message"]


def test_errors_never_leak_stack_traces(client, monkeypatch):
    from app.services import stats

    monkeypatch.setattr(stats, "overview", lambda *a, **k: 1 / 0)
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get(f"{API}/stats/overview")
    assert r.status_code == 500 and "ZeroDivision" not in r.text and "Traceback" not in r.text
    assert r.json()["error"]["code"] == "internal_error"


def test_security_headers_and_request_id(client):
    r = client.get(f"{API}/health", headers={"X-Request-ID": "abc123"})
    assert (
        r.headers["x-request-id"] == "abc123" and r.headers["x-content-type-options"] == "nosniff"
    )
    assert "x-request-id" in client.get(f"{API}/health").headers


def test_cors_allows_only_configured_origins(client):
    ok = client.get(f"{API}/health", headers={"Origin": "http://localhost:5173"})
    bad = client.get(f"{API}/health", headers={"Origin": "http://evil.example"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


def test_rate_limit_returns_429_with_envelope_and_retry_after(monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setattr(get_settings(), "rate_limit_default", "5/minute")
    with TestClient(create_app()) as c:
        codes = [c.get(f"{API}/models").status_code for _ in range(8)]
        r = c.get(f"{API}/models")
        assert c.get(f"{API}/health").status_code == 200, "liveness probe is exempt"
    assert codes[:5] == [200] * 5 and set(codes[5:]) == {429}
    assert r.json()["error"]["code"] == "rate_limited" and int(r.headers["retry-after"]) >= 1


def test_upload_has_stricter_budget_than_default(monkeypatch, doc_en):
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setattr(get_settings(), "rate_limit_upload", "2/minute")
    with TestClient(create_app()) as c:
        codes = [
            c.post(f"{API}/documents", files={"file": ("x.txt", b"hi", "text/plain")}).status_code
            for _ in range(4)
        ]
        assert c.get(f"{API}/models").status_code == 200
    assert codes == [415, 415, 429, 429]


def test_forwarded_for_ignored_unless_proxy_trusted(monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setattr(get_settings(), "rate_limit_default", "2/minute")
    with TestClient(create_app()) as c:  # spoofing a new IP per request must not bypass the limit
        codes = [
            c.get(f"{API}/models", headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code
            for i in range(4)
        ]
    assert codes == [200, 200, 429, 429]
    monkeypatch.setattr(get_settings(), "trust_proxy_headers", True)
    with TestClient(create_app()) as c:
        codes = [
            c.get(f"{API}/models", headers={"X-Forwarded-For": f"10.0.1.{i}"}).status_code
            for i in range(4)
        ]
    assert codes == [200] * 4


def test_list_settings_accept_comma_separated_env(monkeypatch):
    """Docker/compose pass lists as plain comma-separated strings, not JSON."""
    from app.core.config import Settings

    monkeypatch.setenv("TEA_CORS_ORIGINS", "http://a.example, http://b.example")
    monkeypatch.setenv("TEA_DEFAULT_LANGUAGES", "en,pl")
    s = Settings()
    assert s.cors_origins == ["http://a.example", "http://b.example"]
    assert s.default_languages == ["en", "pl"]

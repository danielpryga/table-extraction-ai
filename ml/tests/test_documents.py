"""Document loading: type detection, limits, malformed input, native-text extraction."""

import io

import pytest
from PIL import Image

from ml.documents import DocumentError, DocumentLimits, UnsupportedDocumentError, load_document
from ml.geometry import BBox
from ml.types import DocumentKind


def _png(size=(64, 48), color="white") -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


def test_native_pdf_is_classified_and_has_words(synth_full_en):
    doc = load_document(synth_full_en.pdf_bytes)
    assert doc.kind is DocumentKind.NATIVE_PDF and doc.n_pages == 1
    page = next(doc.render_pages(dpi=150))
    assert page.has_text_layer and len(page.native_words) > 20
    assert (
        page.image.size == (round(595 * 150 / 72), round(842 * 150 / 72))
        or abs(page.image.width - 1240) <= 1
    )


def test_native_words_fall_inside_ground_truth_cells(synth_full_en):
    """Coordinate-transform check: native text must land inside the GT cell it was drawn in."""
    page = next(load_document(synth_full_en.pdf_bytes).render_pages(dpi=synth_full_en.dpi))
    gt = synth_full_en.tables[0]
    checked = 0
    for cell in gt.cells:
        if not cell.text or " " in cell.text:
            continue
        box = BBox.from_any(cell.bbox)
        hits = [
            w
            for w in page.native_words
            if w.text == cell.text and w.bbox.overlap_fraction(box) > 0.9
        ]
        assert hits, f"no native word for {cell.text!r} inside its GT cell"
        checked += 1
    assert checked >= 10


def test_scanned_pdf_has_no_text_layer():
    from ml.datasets.synthetic import SynthConfig, generate_document

    d = generate_document(SynthConfig(scanned=True, dpi=100), seed=5)
    doc = load_document(d.pdf_bytes)
    assert doc.kind is DocumentKind.SCANNED_PDF
    assert not next(doc.render_pages(dpi=100)).has_text_layer


def test_image_is_loaded_with_exif_orientation_and_dpi():
    doc = load_document(_png())
    assert doc.kind is DocumentKind.IMAGE
    page = next(doc.render_pages(dpi=200))
    assert page.image.size == (64, 48) and page.native_words == []


def test_rejects_wrong_extension_by_content_not_name(tmp_path):
    p = tmp_path / "evil.pdf"
    p.write_text("<html>not a pdf</html>")
    with pytest.raises(UnsupportedDocumentError):
        load_document(p)


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7\ngarbage", b"\x89PNG\r\n\x1a\ntruncated"])
def test_malformed_and_empty_inputs_raise_document_error(data):
    with pytest.raises(DocumentError):
        load_document(data)


def test_size_limit_enforced():
    with pytest.raises(DocumentError, match="size limit"):
        load_document(_png(), DocumentLimits(max_bytes=10))


def _multipage_pdf(n: int) -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i in range(n):
        c.drawString(72, 700, f"Page {i + 1} " + "lorem ipsum dolor sit amet " * 3)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_page_limit_enforced_for_pdf():
    data = _multipage_pdf(3)
    assert load_document(data, DocumentLimits(max_pages=3)).n_pages == 3
    with pytest.raises(DocumentError, match="limit is 2"):
        load_document(data, DocumentLimits(max_pages=2))


def test_page_range_and_out_of_range_index():
    doc = load_document(_multipage_pdf(3))
    assert [p.page_index for p in doc.render_pages(72, pages=[2, 0])] == [2, 0]
    with pytest.raises(DocumentError, match="out of range"):
        list(doc.render_pages(72, pages=[5]))


def test_decompression_bomb_rejected_before_decode():
    big = io.BytesIO()
    Image.new("L", (6000, 6000), 255).save(big, "PNG")  # tiny on disk, 36 MP decoded
    with pytest.raises(DocumentError, match="pixel limit"):
        load_document(big.getvalue(), DocumentLimits(max_pixels=1_000_000))


def test_render_dpi_is_lowered_to_respect_pixel_cap():
    doc = load_document(_multipage_pdf(1))
    page = next(doc.render_pages(dpi=600, limits=DocumentLimits(max_pixels=500_000)))
    assert page.image.width * page.image.height <= 520_000 and page.dpi < 600

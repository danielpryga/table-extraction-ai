"""Document loading, analysis and page rendering with defensive limits.

Native PDFs yield word-level text with coordinates so OCR can be skipped.
"""

from __future__ import annotations

import io
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import filetype
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from ml.geometry import pdf_rect_to_pixels
from ml.types import DocumentKind, PageImage, Word

PDF_MIME = "application/pdf"
IMAGE_MIMES = {"image/png", "image/jpeg", "image/tiff"}
MIN_TEXT_CHARS = 20  # fewer meaningful characters than this => page counts as "no text layer"


class DocumentError(Exception):
    """Document is malformed, unreadable or exceeds configured limits."""


class UnsupportedDocumentError(DocumentError):
    """File type is not one of PDF / PNG / JPEG / TIFF."""


@dataclass(frozen=True, slots=True)
class DocumentLimits:
    max_bytes: int = 50 * 1024 * 1024
    max_pages: int = 200
    max_pixels: int = 40_000_000  # per rendered page / image (decompression-bomb guard)


@dataclass(slots=True)
class LoadedDocument:
    kind: DocumentKind
    mime: str
    n_pages: int
    page_has_text: list[bool]
    _pdf: pdfium.PdfDocument | None = field(default=None, repr=False)
    _image: Image.Image | None = field(default=None, repr=False)
    _frames: int = 1

    def render_pages(
        self, dpi: float = 200, pages: list[int] | None = None, limits: DocumentLimits | None = None
    ) -> Iterator[PageImage]:
        """Lazily render pages (0-based indices) so memory stays bounded on long documents."""
        limits = limits or DocumentLimits()
        for idx in pages if pages is not None else range(self.n_pages):
            if not 0 <= idx < self.n_pages:
                raise DocumentError(f"Page index {idx} out of range (document has {self.n_pages})")
            if self._pdf is not None:
                yield _render_pdf_page(self._pdf, idx, dpi, limits)
            else:
                yield _render_image_frame(self._image, idx, dpi)

    def close(self) -> None:
        if self._pdf is not None:
            self._pdf.close()
        if self._image is not None:
            self._image.close()


def detect_mime(data: bytes) -> str:
    kind = filetype.guess(data[:8192])
    mime = kind.mime if kind else ""
    if mime not in {PDF_MIME, *IMAGE_MIMES}:
        raise UnsupportedDocumentError(
            f"Unsupported or unrecognised file type: {mime or 'unknown'}"
        )
    return mime


def load_document(
    source: bytes | str | Path, limits: DocumentLimits | None = None
) -> LoadedDocument:
    """Validate (by content, never by extension) and open a document."""
    limits = limits or DocumentLimits()
    data = Path(source).read_bytes() if isinstance(source, str | Path) else bytes(source)
    if len(data) == 0:
        raise DocumentError("File is empty")
    if len(data) > limits.max_bytes:
        raise DocumentError(f"File exceeds size limit of {limits.max_bytes} bytes")
    mime = detect_mime(data)
    if mime == PDF_MIME:
        return _open_pdf(data, limits)
    return _open_image(data, mime, limits)


def _open_pdf(data: bytes, limits: DocumentLimits) -> LoadedDocument:
    try:
        pdf = pdfium.PdfDocument(data)
        n = len(pdf)
    except Exception as exc:  # pdfium raises PdfiumError for malformed / encrypted files
        raise DocumentError(f"Malformed or unreadable PDF: {exc}") from exc
    if n == 0:
        pdf.close()
        raise DocumentError("PDF has no pages")
    if n > limits.max_pages:
        pdf.close()
        raise DocumentError(f"PDF has {n} pages; limit is {limits.max_pages}")
    has_text = []
    for i in range(n):
        try:
            tp = pdf[i].get_textpage()
            text = tp.get_text_range()
            has_text.append(sum(not ch.isspace() for ch in text) >= MIN_TEXT_CHARS)
            tp.close()
        except Exception:
            has_text.append(False)
    if all(has_text):
        kind = DocumentKind.NATIVE_PDF
    elif not any(has_text):
        kind = DocumentKind.SCANNED_PDF
    else:
        kind = DocumentKind.HYBRID_PDF
    return LoadedDocument(kind=kind, mime=PDF_MIME, n_pages=n, page_has_text=has_text, _pdf=pdf)


def _open_image(data: bytes, mime: str, limits: DocumentLimits) -> LoadedDocument:
    try:
        img = Image.open(io.BytesIO(data))  # lazy: reads the header only
        # Explicit check on the declared size *before* decoding. We deliberately do not touch the
        # process-global Image.MAX_IMAGE_PIXELS, which would leak between requests.
        if img.width * img.height > limits.max_pixels:
            raise DocumentError("Image dimensions exceed the pixel limit")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img.load()  # force full decode now so corrupt data fails here
    except DocumentError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DocumentError("Image dimensions exceed the pixel limit") from exc
    except Exception as exc:
        raise DocumentError(f"Malformed or unreadable image: {exc}") from exc
    frames = getattr(img, "n_frames", 1)
    if frames > limits.max_pages:
        raise DocumentError(f"Image has {frames} frames; limit is {limits.max_pages}")
    return LoadedDocument(
        kind=DocumentKind.IMAGE, mime=mime, n_pages=frames, page_has_text=[False] * frames,
        _image=img, _frames=frames,
    )  # fmt: skip


def _render_pdf_page(
    pdf: pdfium.PdfDocument, idx: int, dpi: float, limits: DocumentLimits
) -> PageImage:
    page = pdf[idx]
    w_pt, h_pt = page.get_size()
    scale = dpi / 72.0
    if w_pt * h_pt * scale * scale > limits.max_pixels:  # lower dpi instead of failing
        scale = (limits.max_pixels / (w_pt * h_pt)) ** 0.5
    try:
        image = page.render(scale=scale).to_pil().convert("RGB")
    except Exception as exc:
        raise DocumentError(f"Failed to render page {idx}: {exc}") from exc
    words = extract_native_words(page, h_pt, scale)
    return PageImage(
        page_index=idx, image=image, dpi=scale * 72.0, native_words=words,
        has_text_layer=len(words) >= 3,
    )  # fmt: skip


def extract_native_words(page: pdfium.PdfPage, page_height_pt: float, scale: float) -> list[Word]:
    """Build word boxes (pixel space) from the PDF text layer using character boxes."""
    textpage = page.get_textpage()
    try:
        n = textpage.count_chars()
        if n == 0:
            return []
        text = textpage.get_text_range(0, n)
        words: list[Word] = []
        cur: list[tuple[str, tuple[float, float, float, float]]] = []

        def flush() -> None:
            if not cur:
                return
            l = min(b[0] for _, b in cur)  # noqa: E741
            btm = min(b[1] for _, b in cur)
            r = max(b[2] for _, b in cur)
            t = max(b[3] for _, b in cur)
            if r > l and t > btm:
                bbox = pdf_rect_to_pixels(l, btm, r, t, page_height_pt, scale)
                words.append(Word("".join(c for c, _ in cur), bbox, 1.0, "native"))
            cur.clear()

        for i in range(min(n, len(text))):
            ch = text[i]
            if ch.isspace() or ch in "\r\n\x00":
                flush()
                continue
            box = textpage.get_charbox(i)
            if cur and _starts_new_word(cur[-1][1], box, max(b[3] - b[1] for _, b in cur)):
                flush()
            cur.append((ch, box))
        flush()
        return words
    finally:
        textpage.close()


def _starts_new_word(
    prev: tuple[float, float, float, float],
    box: tuple[float, float, float, float],
    word_height: float,
) -> bool:
    """Break on a new line, or when the gap is wider than ~0.8 of the word's tallest glyph.

    ``word_height`` is the tallest glyph so far: punctuation boxes are short and would otherwise
    make the threshold too tight (splitting "55,08" after the comma).
    """
    ref_h = max(word_height, 1e-3)
    gap = box[0] - prev[2]
    same_line = abs((box[1] + box[3]) / 2 - (prev[1] + prev[3]) / 2) < ref_h * 0.6
    return (not same_line) or gap > ref_h * 0.8 or gap < -ref_h * 2


def _render_image_frame(img: Image.Image | None, idx: int, dpi: float) -> PageImage:
    assert img is not None
    img.seek(idx)
    frame = ImageOps.exif_transpose(img.copy()).convert("RGB")
    declared = img.info.get("dpi")
    src_dpi = float(declared[0]) if declared and declared[0] and declared[0] >= 36 else dpi
    return PageImage(page_index=idx, image=frame, dpi=src_dpi)

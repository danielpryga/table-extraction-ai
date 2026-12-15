"""Tesseract baseline engine (optional; needs the external ``tesseract`` binary)."""

from __future__ import annotations

import shutil

from PIL import Image

from ml.geometry import BBox
from ml.ocr.base import OCRUnavailableError, register, validate_languages
from ml.types import Word

_LANG = {"en": "eng", "pl": "pol"}


def is_available() -> bool:
    return shutil.which("tesseract") is not None


class TesseractEngine:
    name = "tesseract"
    word_level = True

    def __init__(
        self, psm: int = 11, min_confidence: float = 0.0, combine_languages: bool = False
    ) -> None:
        # psm 11 (sparse text): psm 6 returned no words at all on ruled table crops in our
        # synthetic scans (see benchmarks/RESULTS.md, OCR section).
        if not is_available():
            raise OCRUnavailableError("Tesseract binary not found on PATH")
        self.psm = psm
        self.min_confidence = min_confidence
        # Joined models ('eng+pol') are kept only as a benchmark ablation: they turned 'ł' into 't'.
        self.combine_languages = combine_languages

    def recognize(self, image: Image.Image, languages: list[str]) -> list[Word]:
        import pytesseract

        langs = validate_languages(languages)
        # The Polish model also reads English text and, measured on Polish tables, is much better
        # than 'eng+pol' (diacritic accuracy 0.99 vs 0.86, benchmarks/RESULTS.md), so 'pl' wins.
        if self.combine_languages:
            lang = "+".join(_LANG[lang_] for lang_ in langs)
        else:
            lang = _LANG["pl"] if "pl" in langs else _LANG["en"]
        try:
            d = pytesseract.image_to_data(
                image.convert("RGB"), lang=lang, config=f"--psm {self.psm}",
                output_type=pytesseract.Output.DICT,
            )  # fmt: skip
        except pytesseract.TesseractError as exc:
            raise OCRUnavailableError(f"Tesseract failed (missing language data?): {exc}") from exc
        words = []
        for i, text in enumerate(d["text"]):
            conf = float(d["conf"][i])
            if not text.strip() or conf < 0:
                continue
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            if conf / 100 >= self.min_confidence:
                words.append(
                    Word(text.strip(), BBox(x, y, x + w, y + h), conf / 100.0, "tesseract")
                )
        return words


@register("tesseract")
def _factory(**kw: object) -> TesseractEngine:
    return TesseractEngine(**kw)  # type: ignore[arg-type]

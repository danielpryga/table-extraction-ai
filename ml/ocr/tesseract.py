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

    def __init__(self, psm: int = 6, min_confidence: float = 0.0) -> None:
        if not is_available():
            raise OCRUnavailableError("Tesseract binary not found on PATH")
        self.psm = psm
        self.min_confidence = min_confidence

    def recognize(self, image: Image.Image, languages: list[str]) -> list[Word]:
        import pytesseract

        lang = "+".join(_LANG[lang_] for lang_ in validate_languages(languages))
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

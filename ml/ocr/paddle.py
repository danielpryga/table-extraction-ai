"""PaddleOCR engine (optional extra: ``pip install table-extraction-ai[paddle]``).

PaddleOCR returns *line-level* boxes, so the pipeline runs it per cell (``word_level = False``)
to avoid a single line spanning several table columns.
"""

from __future__ import annotations

import importlib.util
import threading
from typing import Any

import numpy as np
from PIL import Image

from ml.geometry import BBox
from ml.ocr.base import OCRUnavailableError, register, validate_languages
from ml.types import Word

# PaddleOCR resolves 'pl' to its Latin-script recognition model itself (verified: 'pl' is in
# paddleocr LATIN_LANGS for 3.8; the bare code 'latin' is NOT accepted).
_LANG = {"en": "en", "pl": "pl"}
_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def is_available() -> bool:
    return (
        importlib.util.find_spec("paddleocr") is not None
        and importlib.util.find_spec("paddle") is not None
    )


def _get(lang: str) -> Any:
    with _LOCK:
        if lang not in _CACHE:
            try:
                from paddleocr import PaddleOCR

                _CACHE[lang] = PaddleOCR(
                    lang=lang, use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False,
                    enable_mkldnn=False,  # oneDNN kernels fail on some PIR attributes (CPU)
                )  # fmt: skip
            except Exception as exc:  # model download / import failures
                raise OCRUnavailableError(f"PaddleOCR could not be initialised: {exc}") from exc
        return _CACHE[lang]


class PaddleOCREngine:
    name = "paddleocr"
    word_level = False

    def __init__(self, min_confidence: float = 0.0) -> None:
        if not is_available():
            raise OCRUnavailableError("paddleocr / paddlepaddle are not installed")
        self.min_confidence = min_confidence

    def recognize(self, image: Image.Image, languages: list[str]) -> list[Word]:
        langs = validate_languages(languages)
        # One model per call: the Polish (Latin-extended) model also reads English text.
        lang = _LANG["pl"] if "pl" in langs else _LANG["en"]
        arr = np.asarray(image.convert("RGB"))
        if min(arr.shape[:2]) < 8:
            return []
        out: list[Word] = []
        for res in _get(lang).predict(arr):
            texts, scores = res["rec_texts"], res["rec_scores"]
            polys = res["rec_polys"] if "rec_polys" in res else res["dt_polys"]
            for text, score, poly in zip(texts, scores, polys, strict=False):
                pts = np.asarray(poly, dtype=float).reshape(-1, 2)
                if not text.strip() or float(score) < self.min_confidence:
                    continue
                box = BBox(
                    float(pts[:, 0].min()),
                    float(pts[:, 1].min()),
                    float(pts[:, 0].max()),
                    float(pts[:, 1].max()),
                )
                out.append(Word(text.strip(), box, float(score), "paddleocr"))
        return out


@register("paddleocr")
def _factory(**kw: Any) -> PaddleOCREngine:
    return PaddleOCREngine(**kw)

"""Native PDF text 'engine': returns the embedded text layer, no recognition performed."""

from __future__ import annotations

from PIL import Image

from ml.geometry import BBox
from ml.ocr.base import register
from ml.types import Word


class NativeTextEngine:
    name = "native"
    word_level = True

    def __init__(self, words: list[Word] | None = None) -> None:
        self._words = words or []

    def set_words(self, words: list[Word]) -> None:
        self._words = words

    def recognize(self, image: Image.Image, languages: list[str]) -> list[Word]:
        box = BBox(0, 0, *image.size)
        return [w for w in self._words if w.bbox.overlap_fraction(box) > 0.5]


@register("native")
def _factory(**_: object) -> NativeTextEngine:
    return NativeTextEngine()

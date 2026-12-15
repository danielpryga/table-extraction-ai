"""Pluggable OCR engine interface and registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from PIL import Image

from ml.geometry import BBox
from ml.types import Word

SUPPORTED_LANGUAGES = ("en", "pl")


class OCRUnavailableError(RuntimeError):
    """Engine is installed incorrectly or its binary/weights are missing."""


@runtime_checkable
class OCREngine(Protocol):
    name: str
    #: True if the engine returns word-level boxes; False means line-level (use per-cell OCR).
    word_level: bool

    def recognize(self, image: Image.Image, languages: list[str]) -> list[Word]:
        """Return words with boxes in the pixel space of ``image`` and confidences in 0..1."""
        ...


def validate_languages(languages: list[str]) -> list[str]:
    bad = [lang for lang in languages if lang not in SUPPORTED_LANGUAGES]
    if bad or not languages:
        raise ValueError(
            f"Unsupported language(s) {bad or languages}; supported: {SUPPORTED_LANGUAGES}"
        )
    return languages


def crop_words_to_page(words: list[Word], origin: tuple[float, float]) -> list[Word]:
    """Translate crop-space words back to page space."""
    ox, oy = origin
    return [Word(w.text, BBox(w.bbox.x0 + ox, w.bbox.y0 + oy, w.bbox.x1 + ox, w.bbox.y1 + oy),
                 w.confidence, w.source) for w in words]  # fmt: skip


_REGISTRY: dict[str, Callable[..., OCREngine]] = {}


def register(name: str):
    def deco(factory: Callable[..., OCREngine]):
        _REGISTRY[name] = factory
        return factory

    return deco


def get_ocr_engine(name: str, **kwargs) -> OCREngine:
    from ml.ocr import native, paddle, tesseract  # noqa: F401  (populate registry)

    if name not in _REGISTRY:
        raise ValueError(f"Unknown OCR engine '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available_engines() -> dict[str, bool]:
    """Engine name -> whether it can run in this environment (cheap check)."""
    from ml.ocr import paddle, tesseract

    return {
        "native": True,
        "tesseract": tesseract.is_available(),
        "paddleocr": paddle.is_available(),
    }

"""OCR engines: fast mocked unit tests plus real-engine integration tests.

Real tests are marked ``tesseract`` / ``paddle`` and skip when the engine is missing; they run in the
``table-extraction-ai-test`` image (docs/development/TESTING.md). Text is rendered with DejaVu Sans,
which contains the Polish diacritics.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ml.evaluation.metrics import cer, norm_text
from ml.ocr import OCRUnavailableError, get_ocr_engine
from ml.ocr import paddle as paddle_mod
from ml.ocr import tesseract as tess_mod
from ml.ocr.base import crop_words_to_page, validate_languages
from ml.types import Word

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial.ttf",
]
EN_TEXT = "Quarterly revenue 2021 total 1,234.50"
PL_TEXT = "Wrocław Łódź Gdańsk Żółć Kraków"


def _font(size: int = 34):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    pytest.skip("no Unicode TrueType font available")


def render(text: str) -> Image.Image:
    font = _font()
    img = Image.new("RGB", (int(len(text) * 22) + 40, 80), "white")
    ImageDraw.Draw(img).text((20, 18), text, fill="black", font=font)
    return img


def joined(words: list[Word]) -> str:
    return "".join(w.text for w in sorted(words, key=lambda w: w.bbox.x0))


# ------------------------------------------------------------------ mocked (always run) ---------


class _FakeResult(dict):
    pass


class _FakePaddle:
    def __init__(self, results):
        self.results = results

    def predict(self, arr):
        assert arr.ndim == 3
        return self.results


def test_validate_languages_and_crop_translation():
    assert validate_languages(["en", "pl"]) == ["en", "pl"]
    for bad in ([], ["de"]):
        with pytest.raises(ValueError):
            validate_languages(bad)
    w = Word("a", __import__("ml.geometry", fromlist=["BBox"]).BBox(1, 2, 3, 4), 0.9, "x")
    moved = crop_words_to_page([w], (10, 20))[0]
    assert moved.bbox.to_list() == [11, 22, 13, 24] and moved.confidence == 0.9


def test_paddle_engine_parses_lines_and_filters(monkeypatch):
    res = _FakeResult(
        rec_texts=["Hello", "  ", "low"],
        rec_scores=[0.95, 0.9, 0.2],
        rec_polys=[
            [[1, 2], [30, 2], [30, 12], [1, 12]],
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[5, 5], [9, 5], [9, 9], [5, 9]],
        ],
    )
    monkeypatch.setattr(paddle_mod, "is_available", lambda: True)
    monkeypatch.setattr(paddle_mod, "_get", lambda lang: _FakePaddle([res]))
    words = paddle_mod.PaddleOCREngine(min_confidence=0.5).recognize(
        Image.new("RGB", (40, 40)), ["en"]
    )
    assert [w.text for w in words] == ["Hello"]
    assert words[0].bbox.to_list() == [1, 2, 30, 12] and words[0].source == "paddleocr"
    # falls back to dt_polys when rec_polys is absent, and tiny crops are skipped
    res2 = _FakeResult(
        rec_texts=["x"], rec_scores=[0.8], dt_polys=[[[0, 0], [4, 0], [4, 4], [0, 4]]]
    )
    monkeypatch.setattr(paddle_mod, "_get", lambda lang: _FakePaddle([res2]))
    eng = paddle_mod.PaddleOCREngine()
    assert eng.recognize(Image.new("RGB", (40, 40)), ["pl"])[0].text == "x"
    assert eng.recognize(Image.new("RGB", (40, 4)), ["pl"]) == []


def test_paddle_selects_polish_model_when_requested(monkeypatch):
    seen: list[str] = []

    def fake_get(lang):
        seen.append(lang)
        return _FakePaddle([])

    monkeypatch.setattr(paddle_mod, "is_available", lambda: True)
    monkeypatch.setattr(paddle_mod, "_get", fake_get)
    eng = paddle_mod.PaddleOCREngine()
    eng.recognize(Image.new("RGB", (40, 40)), ["en"])
    eng.recognize(Image.new("RGB", (40, 40)), ["en", "pl"])
    assert seen == ["en", "pl"]


def test_paddle_unavailable_and_init_failure(monkeypatch):
    monkeypatch.setattr(paddle_mod, "is_available", lambda: False)
    with pytest.raises(OCRUnavailableError):
        paddle_mod.PaddleOCREngine()
    boom = types.ModuleType("paddleocr")

    def _raise(**_kw):
        raise RuntimeError("no weights")

    boom.PaddleOCR = _raise  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", boom)
    monkeypatch.setattr(paddle_mod, "_CACHE", {})
    with pytest.raises(OCRUnavailableError, match="could not be initialised"):
        paddle_mod._get("en")


def _fake_pytesseract(data=None, error=False):
    m = types.ModuleType("pytesseract")

    class TesseractError(RuntimeError):
        pass

    m.TesseractError = TesseractError  # type: ignore[attr-defined]
    m.Output = types.SimpleNamespace(DICT="dict")  # type: ignore[attr-defined]
    calls = []

    def image_to_data(img, lang, config, output_type):
        calls.append((lang, config))
        if error:
            raise TesseractError("Failed loading language 'pol'")
        return data

    m.image_to_data = image_to_data  # type: ignore[attr-defined]
    m.calls = calls  # type: ignore[attr-defined]
    return m


def test_tesseract_parses_words_and_builds_language_string(monkeypatch):
    data = {
        "text": ["Wrocław", "", "bad", "ok"], "conf": [91, 95, -1, 30],
        "left": [10, 0, 0, 100], "top": [5, 0, 0, 5], "width": [60, 0, 0, 20], "height": [12, 0, 0, 12],
    }  # fmt: skip
    fake = _fake_pytesseract(data)
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    monkeypatch.setattr(tess_mod, "is_available", lambda: True)
    eng = tess_mod.TesseractEngine(min_confidence=0.5)
    words = eng.recognize(Image.new("RGB", (200, 40)), ["en", "pl"])
    assert [w.text for w in words] == ["Wrocław"]
    assert words[0].confidence == pytest.approx(0.91) and words[0].bbox.to_list() == [10, 5, 70, 17]
    assert fake.calls == [("pol", "--psm 11")]
    tess_mod.TesseractEngine(combine_languages=True).recognize(
        Image.new("RGB", (200, 40)), ["en", "pl"]
    )
    tess_mod.TesseractEngine().recognize(Image.new("RGB", (200, 40)), ["en"])
    assert [c[0] for c in fake.calls] == ["pol", "eng+pol", "eng"]


def test_tesseract_missing_language_data_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", _fake_pytesseract(error=True))
    monkeypatch.setattr(tess_mod, "is_available", lambda: True)
    with pytest.raises(OCRUnavailableError, match="missing language data"):
        tess_mod.TesseractEngine().recognize(Image.new("RGB", (50, 20)), ["pl"])


def test_tesseract_binary_missing(monkeypatch):
    monkeypatch.setattr(tess_mod.shutil, "which", lambda _: None)
    assert tess_mod.is_available() is False
    with pytest.raises(OCRUnavailableError):
        tess_mod.TesseractEngine()


# ------------------------------------------------------------------ real engines ---------------


@pytest.mark.tesseract
@pytest.mark.skipif(not tess_mod.is_available(), reason="tesseract binary not installed")
class TestRealTesseract:
    def test_language_packs_installed(self):
        import pytesseract

        langs = set(pytesseract.get_languages())
        assert {"eng", "pol"} <= langs

    def test_english_text_is_read(self):
        words = get_ocr_engine("tesseract").recognize(render(EN_TEXT), ["en"])
        assert cer(norm_text(EN_TEXT), joined(words)) < 0.1
        assert all(0.0 <= w.confidence <= 1.0 and w.bbox.width > 0 for w in words)

    def test_polish_diacritics_are_preserved(self):
        words = get_ocr_engine("tesseract").recognize(render(PL_TEXT), ["pl"])
        out = joined(words)
        # original characters must survive; nothing may be silently ASCII-folded
        assert cer(norm_text(PL_TEXT), out) < 0.15, out
        assert any(ch in out for ch in "łóńżćĆŁŻ"), out

    def test_polish_text_without_polish_pack_loses_diacritics(self):
        """Documents why ``languages`` must include 'pl': the English model cannot emit them."""
        pl = joined(get_ocr_engine("tesseract").recognize(render(PL_TEXT), ["pl"]))
        en = joined(get_ocr_engine("tesseract").recognize(render(PL_TEXT), ["en"]))
        diacritics = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
        assert sum(c in diacritics for c in pl) >= sum(c in diacritics for c in en)

    def test_blank_image_returns_no_words(self):
        assert (
            get_ocr_engine("tesseract").recognize(Image.new("RGB", (200, 60), "white"), ["en"])
            == []
        )


@pytest.mark.paddle
@pytest.mark.skipif(not paddle_mod.is_available(), reason="paddleocr not installed")
class TestRealPaddle:
    def test_english_text_is_read(self):
        words = get_ocr_engine("paddleocr").recognize(render(EN_TEXT), ["en"])
        assert cer(norm_text(EN_TEXT), norm_text("".join(w.text for w in words))) < 0.1
        assert all(0.0 <= w.confidence <= 1.0 for w in words)

    def test_polish_diacritics_are_preserved(self):
        words = get_ocr_engine("paddleocr").recognize(render(PL_TEXT), ["pl"])
        out = norm_text("".join(w.text for w in words))
        assert cer(norm_text(PL_TEXT), out) < 0.2, out

    def test_box_geometry_is_inside_image(self):
        img = render(EN_TEXT)
        for w in get_ocr_engine("paddleocr").recognize(img, ["en"]):
            assert 0 <= w.bbox.x0 < w.bbox.x1 <= img.width + 2
            assert np.isfinite(w.confidence)

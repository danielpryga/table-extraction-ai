"""Pipeline orchestration with fake models (fast, deterministic)."""

import pytest

from ml.geometry import BBox
from ml.ocr import OCRUnavailableError, available_engines, get_ocr_engine
from ml.pipeline import PipelineConfig, ProcessingCancelled, TableExtractionPipeline
from ml.types import Detection, DocumentKind, StructureElement


class GTDetector:
    """Returns the ground-truth table box: isolates everything *except* detection."""

    def __init__(self, doc):
        self.boxes = [BBox.from_any(t.bbox) for t in doc.tables]

    def detect(self, image):
        return [Detection(b, 0.99) for b in self.boxes]


class GTRecognizer:
    def __init__(self, doc):
        self.gt = doc.tables

    def recognize(self, image, table_bbox):
        t = next(t for t in self.gt if BBox.from_any(t.bbox).iou(table_bbox) > 0.9)
        els = [StructureElement("table row", BBox.from_any(b), 0.99) for b in t.row_boxes]
        els += [StructureElement("table column", BBox.from_any(b), 0.99) for b in t.col_boxes]
        els += [StructureElement("table spanning cell", BBox.from_any(c.bbox), 0.99)
                for c in t.cells if c.row_span > 1 or c.col_span > 1]  # fmt: skip
        els.append(
            StructureElement(
                "table column header",
                BBox.from_any(
                    [t.bbox[0], t.row_boxes[0][1], t.bbox[2], t.row_boxes[t.header_rows - 1][3]]
                ),
                0.99,
            )
        )
        return els


def run(doc):
    cfg = PipelineConfig(languages=["pl"] if doc.meta["config"]["language"] == "pl" else ["en"])
    return TableExtractionPipeline(cfg, GTDetector(doc), GTRecognizer(doc)).process_document(
        doc.pdf_bytes
    )


def test_perfect_structure_gives_exact_text_reconstruction(synth_pl_merged):
    """With ground-truth structure, native text + assignment must reproduce every GT cell."""
    res = run(synth_pl_merged)
    assert res.kind is DocumentKind.NATIVE_PDF and res.pages[0].ocr_engine == "native"
    table = res.pages[0].tables[0]
    gt = synth_pl_merged.tables[0]
    assert (table.n_rows, table.n_cols, table.header_rows) == (gt.n_rows, gt.n_cols, gt.header_rows)
    got = {(c.row, c.col): c for c in table.cells}
    for g in gt.cells:
        c = got[(g.row, g.col)]
        assert (c.row_span, c.col_span) == (g.row_span, g.col_span)
        assert c.text == g.text, (g.row, g.col)
    assert table.review_count == 0


def test_merged_cells_and_types_survive_pipeline(synth_pl_merged):
    t = run(synth_pl_merged).pages[0].tables[0]
    assert any(c.col_span > 1 for c in t.cells) and any(c.row_span > 1 for c in t.cells)
    assert {x.value for x in t.column_types} & {
        "decimal",
        "date",
        "currency",
        "percentage",
        "integer",
    }


def test_progress_and_cancellation(synth_full_en):
    events = []
    pipe = TableExtractionPipeline(
        PipelineConfig(), GTDetector(synth_full_en), GTRecognizer(synth_full_en)
    )
    pipe.process_document(synth_full_en.pdf_bytes, progress=lambda f, m: events.append((f, m)))
    assert events[0][0] == 0.0 and events[-1] == (1.0, "Done")
    with pytest.raises(ProcessingCancelled):
        pipe.process_document(synth_full_en.pdf_bytes, should_cancel=lambda: True)


def test_page_selection(synth_full_en):
    pipe = TableExtractionPipeline(
        PipelineConfig(pages=[0]), GTDetector(synth_full_en), GTRecognizer(synth_full_en)
    )
    assert [p.page_index for p in pipe.process_document(synth_full_en.pdf_bytes).pages] == [0]


def test_scanned_page_without_ocr_engine_fails_loudly_not_silently():
    from ml.datasets.synthetic import SynthConfig, generate_document

    doc = generate_document(SynthConfig(scanned=True, dpi=100), seed=5)
    pipe = TableExtractionPipeline(
        PipelineConfig(ocr_engine="native"), GTDetector(doc), GTRecognizer(doc)
    )
    with pytest.raises(OCRUnavailableError):
        pipe.process_document(doc.pdf_bytes)


def test_scanned_page_uses_injected_ocr_engine(monkeypatch):
    from ml.datasets.synthetic import SynthConfig, generate_document
    from ml.types import Word

    doc = generate_document(SynthConfig(scanned=True, dpi=100, border_style="full"), seed=5)

    class FakeOCR:
        name, word_level = "fake", True
        calls = 0

        def recognize(self, image, languages):
            FakeOCR.calls += 1
            return [Word("X", BBox(5, 5, 20, 15), 0.9, "fake")]

    cfg = PipelineConfig(
        preprocess=__import__("ml.preprocessing", fromlist=["x"]).PreprocessConfig(
            detect_orientation=False, deskew=False, target_dpi=None
        ),
        dpi=100,
    )
    res = TableExtractionPipeline(
        cfg, GTDetector(doc), GTRecognizer(doc), ocr=FakeOCR()
    ).process_document(doc.pdf_bytes)
    assert (
        res.kind is DocumentKind.SCANNED_PDF
        and res.pages[0].ocr_engine == "fake"
        and FakeOCR.calls == 1
    )


def test_ocr_registry():
    avail = available_engines()
    assert avail["native"] is True and set(avail) == {"native", "tesseract", "paddleocr"}
    with pytest.raises(ValueError):
        get_ocr_engine("nope")


def test_ocr_language_validation():
    from ml.ocr.base import validate_languages

    assert validate_languages(["en", "pl"]) == ["en", "pl"]
    with pytest.raises(ValueError):
        validate_languages(["de"])

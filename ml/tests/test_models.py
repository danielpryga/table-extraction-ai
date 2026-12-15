"""Model wrappers: fast tests with stubbed networks + real-model integration tests (-m model)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ml.geometry import BBox
from ml.models import TableDetector, TableStructureRecognizer, resolve_device
from ml.models import tatr as tatr_mod
from ml.models.classical import ClassicalTableDetector

# ---------------------------------------------------------------- stubbed network ------------


class _Proc:
    """Mimics the HF image processor: records what it was given, returns fixed boxes."""

    def __init__(self):
        self.seen = []

    def __call__(self, images, return_tensors, do_resize=True):
        self.seen.append((images.size, do_resize))
        return {"pixel_values": torch.zeros(1, 3, 8, 8)}

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        h, w = target_sizes[0]
        assert outputs is not None
        scores = torch.tensor([0.95, 0.9, 0.2])
        labels = torch.tensor([0, 1, 1])
        boxes = torch.tensor([[0.1 * w, 0.1 * h, 0.9 * w, 0.5 * h], [0, 0, w, h / 2], [5, 5, 6, 6]])
        keep = scores > threshold  # like the real post-processor
        return [{"scores": scores[keep], "labels": labels[keep], "boxes": boxes[keep]}]


class _Model:
    config = SimpleNamespace(id2label={0: "table", 1: "table row"})

    def __call__(self, **kw):
        assert kw["pixel_values"].ndim == 4
        return object()


def _rec(calls: list, tag: str, obj):
    calls.append(tag)
    return obj


@pytest.fixture
def stub(monkeypatch):
    proc = _Proc()
    monkeypatch.setattr(tatr_mod, "_load", lambda *a: (proc, _Model()))
    return proc


def test_detector_returns_boxes_in_input_pixel_space(stub):
    dets = TableDetector().detect(Image.new("RGB", (400, 600), "white"))
    assert [d.label for d in dets] == ["table"], "'table row' is not a table detection"
    d = dets[0]
    assert d.bbox == BBox(40, 60, 360, 300) and d.score == pytest.approx(0.95)
    assert stub.seen[0][1] is True, "detector lets the processor resize"


def test_structure_boxes_are_translated_back_to_page_coordinates(stub):
    page = Image.new("RGB", (1000, 1000), "white")
    table = BBox(200, 300, 600, 700)
    els = TableStructureRecognizer(crop_padding=20).recognize(page, table)
    assert [e.label for e in els] == [
        "table row"
    ]  # the 'table' label is dropped, low scores filtered
    # the 440x440 crop (400 + 2*20 padding) sits at (180, 280); the stub row is its top half
    assert els[0].bbox == BBox(180, 280, 620, 500)


def test_structure_input_is_resized_to_max_side_and_processor_resize_disabled(stub):
    TableStructureRecognizer(max_side=1000).recognize(
        Image.new("RGB", (2000, 2000), "white"), BBox(0, 0, 800, 400)
    )
    (size, do_resize) = stub.seen[0]
    assert max(size) == 1000 and do_resize is False


def test_crop_is_clipped_to_image_bounds(stub):
    els = TableStructureRecognizer(crop_padding=50).recognize(
        Image.new("RGB", (300, 300), "white"), BBox(0, 0, 300, 300)
    )
    assert all(e.bbox.x0 >= 0 and e.bbox.x1 <= 300 for e in els)


def test_resolve_device_falls_back_to_cpu_without_cuda():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda") == ("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device("auto") in {"cpu", "cuda"}


def test_model_cache_loads_each_model_once(monkeypatch):
    calls: list[str] = []
    import transformers

    class Fake:
        def eval(self):
            return self

        def to(self, d):
            return self

    monkeypatch.setattr(
        transformers.AutoImageProcessor,
        "from_pretrained",
        lambda *a, **k: _rec(calls, "p", object()),
    )
    monkeypatch.setattr(
        transformers.TableTransformerForObjectDetection,
        "from_pretrained",
        lambda *a, **k: _rec(calls, "m", Fake()),
    )
    tatr_mod.clear_model_cache()
    tatr_mod._load("x/y", None, "cpu")
    tatr_mod._load("x/y", None, "cpu")
    assert calls == ["p", "m"]
    tatr_mod.clear_model_cache()


# ---------------------------------------------------------------- classical baseline ---------


def test_classical_detector_finds_bordered_table_matching_ground_truth(synth_full_en):
    dets = ClassicalTableDetector().detect(synth_full_en.image)
    assert len(dets) >= 1
    gt = BBox.from_any(synth_full_en.tables[0].bbox)
    assert max(d.bbox.iou(gt) for d in dets) > 0.8
    assert all(0 <= d.score <= 1 for d in dets)


def test_classical_detector_ignores_blank_and_borderless_pages():
    assert ClassicalTableDetector().detect(Image.new("RGB", (800, 1000), "white")) == []
    from ml.datasets.synthetic import SynthConfig, generate_document

    doc = generate_document(SynthConfig(border_style="none"), seed=7)
    assert ClassicalTableDetector().detect(doc.image) == [], (
        "borderless tables are the baseline's known blind spot"
    )


def test_perspective_correction_straightens_a_skewed_page():
    import cv2

    from ml.preprocessing import correct_perspective

    page = np.full((600, 800, 3), 255, np.uint8)
    cv2.rectangle(page, (40, 40), (760, 560), (0, 0, 0), 3)
    cv2.putText(page, "TABLE", (300, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    src = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], dtype=np.float32)
    dst = np.array([[60, 40], [730, 10], [790, 590], [10, 560]], dtype=np.float32)
    canvas = cv2.warpPerspective(
        page, cv2.getPerspectiveTransform(src, dst), (800, 600), borderValue=(60, 60, 60)
    )
    fixed, applied = correct_perspective(canvas)
    assert applied and fixed.shape[0] > 300
    edge_dark = (fixed[:, :5].mean() + fixed[:5, :].mean()) / 2
    assert edge_dark > 100, "after warping the dark background border must be cropped away"


def test_perspective_leaves_straight_page_untouched():
    from ml.preprocessing import correct_perspective

    page = np.full((300, 400, 3), 255, np.uint8)
    out, applied = correct_perspective(page)
    assert not applied and out is page


# ---------------------------------------------------------------- real models ----------------


@pytest.mark.model
def test_real_detection_and_structure_on_synthetic_fixture(synth_full_en):
    page = synth_full_en.image
    det = TableDetector()
    dets = det.detect(page)
    gt = BBox.from_any(synth_full_en.tables[0].bbox)
    assert dets and dets[0].bbox.iou(gt) > 0.8 and 0.7 <= dets[0].score <= 1.0
    rec = TableStructureRecognizer()
    els = rec.recognize(page, dets[0].bbox)
    rows = [e for e in els if e.label == "table row"]
    cols = [e for e in els if e.label == "table column"]
    assert (
        len(rows) == synth_full_en.tables[0].n_rows and len(cols) == synth_full_en.tables[0].n_cols
    )
    assert all(0.0 <= e.score <= 1.0 and e.bbox.area > 0 for e in els)
    assert det.last_latency_s > 0


@pytest.mark.model
def test_real_end_to_end_reconstructs_text_of_native_pdf(synth_full_en):
    from ml.pipeline import PipelineConfig, TableExtractionPipeline

    res = TableExtractionPipeline(PipelineConfig(languages=["en"])).process_document(
        synth_full_en.pdf_bytes
    )
    t = res.pages[0].tables[0]
    gt = {(c.row, c.col): c.text.replace(" ", "") for c in synth_full_en.tables[0].cells}
    got = {(c.row, c.col): c.text.replace(" ", "") for c in t.cells}
    exact = sum(got.get(k) == v for k, v in gt.items()) / len(gt)
    assert exact >= 0.9, f"cell text match {exact:.2%}"


@pytest.mark.model
def test_real_inference_is_deterministic(synth_full_en):
    det = TableDetector()
    a, b = det.detect(synth_full_en.image), det.detect(synth_full_en.image)
    assert [d.bbox.to_list() for d in a] == [d.bbox.to_list() for d in b]

"""Microsoft Table Transformer (TATR) wrappers for table detection and structure recognition.

Models are loaded lazily and cached per (model id, revision, device) so that worker processes pay
the load cost once. Weights are downloaded from the Hugging Face Hub at first use (MIT licence).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ml.geometry import BBox
from ml.types import Detection, StructureElement

DETECTION_MODEL_ID = "microsoft/table-transformer-detection"
STRUCTURE_MODEL_ID = "microsoft/table-transformer-structure-recognition-v1.1-all"

#: Hugging Face commit hashes the code was verified against (2026-12-15). Pinning means a changed or
#: compromised upstream repo cannot silently alter behaviour. Pass ``revision=`` to override.
PINNED_REVISIONS: dict[str, str] = {
    "microsoft/table-transformer-detection": "2357cbe2b5a5d1c03e54f32764f06058933b65ab",
    STRUCTURE_MODEL_ID: "7587a7ef111d9dcbf8ac695f1376ab7014340a0c",
}


def pinned_revision(model_id: str) -> str | None:
    """Pinned commit for a known hub id; ``None`` for local paths and unknown ids."""
    return PINNED_REVISIONS.get(model_id)


_CACHE: dict[tuple[str, str | None, str], tuple[Any, Any]] = {}
_LOCK = threading.Lock()


def resolve_device(requested: str = "cpu") -> str:
    """Return a usable torch device string. Falls back to CPU instead of failing."""
    import torch

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _load(model_id: str, revision: str | None, device: str) -> tuple[Any, Any]:
    revision = revision or pinned_revision(model_id)
    key = (model_id, revision, device)
    with _LOCK:
        if key not in _CACHE:
            import torch
            from transformers import AutoImageProcessor, TableTransformerForObjectDetection

            processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
            model = TableTransformerForObjectDetection.from_pretrained(model_id, revision=revision)  # type: ignore[arg-type]  # stub says str; None is valid
            model.eval().to(device)
            torch.set_grad_enabled(False)
            _CACHE[key] = (processor, model)
        return _CACHE[key]


def clear_model_cache() -> None:
    with _LOCK:
        _CACHE.clear()


@dataclass(slots=True)
class _Base:
    model_id: str
    device: str = "cpu"
    threshold: float = 0.7
    revision: str | None = None
    #: If set, resize so the longest side equals this (original TATR MaxResize) and bypass the
    #: processor's own resize, whose config is incompatible for the structure checkpoint.
    max_side: int | None = None
    last_latency_s: float = field(default=0.0, init=False)

    def _run(self, image: Image.Image) -> list[tuple[str, float, BBox]]:
        import torch

        processor, model = _load(self.model_id, self.revision, self.device)
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        if self.max_side:
            k = self.max_side / max(rgb.size)
            resized = rgb.resize(
                (max(1, round(rgb.width * k)), max(1, round(rgb.height * k))),
                Image.Resampling.BICUBIC,
            )
            inputs = processor(images=resized, do_resize=False, return_tensors="pt")
        else:
            inputs = processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        w, h = image.size
        res = processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(h, w)]
        )[0]
        self.last_latency_s = time.perf_counter() - t0
        id2label = model.config.id2label
        out = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"], strict=True):
            b = BBox.from_any([float(v) for v in box.tolist()]).clip(w, h)
            if b.area > 0:
                out.append((id2label[int(label)], float(score), b))
        return out


class TableDetector(_Base):
    """Detects ``table`` and ``table rotated`` regions on a full page image."""

    def __init__(
        self, device: str = "cpu", threshold: float = 0.7, model_id: str = DETECTION_MODEL_ID,
        revision: str | None = None,
    ) -> None:  # fmt: skip
        _Base.__init__(
            self,
            model_id=model_id,
            device=resolve_device(device),
            threshold=threshold,
            revision=revision,
        )

    def detect(self, image: Image.Image) -> list[Detection]:
        dets = [
            Detection(b, s, label)
            for label, s, b in self._run(image)
            if label in ("table", "table rotated")
        ]
        return sorted(dets, key=lambda d: (d.bbox.y0, d.bbox.x0))


class TableStructureRecognizer(_Base):
    """Predicts rows, columns, headers and spanning cells inside a cropped table image."""

    def __init__(
        self, device: str = "cpu", threshold: float = 0.6, model_id: str = STRUCTURE_MODEL_ID,
        revision: str | None = None, crop_padding: int = 20, max_side: int = 1000,
    ) -> None:  # fmt: skip
        _Base.__init__(
            self,
            model_id=model_id,
            device=resolve_device(device),
            threshold=threshold,
            revision=revision,
            max_side=max_side,
        )
        self.crop_padding = crop_padding

    def recognize(self, page_image: Image.Image, table_bbox: BBox) -> list[StructureElement]:
        """Return structure elements in **page** pixel coordinates."""
        w, h = page_image.size
        crop_box = table_bbox.pad(self.crop_padding).clip(w, h)
        bx0, by0, bx1, by1 = (float(round(v)) for v in crop_box.to_list())
        crop = page_image.crop((bx0, by0, bx1, by1))
        elements = []
        for label, score, b in self._run(crop):
            if label == "table":
                continue
            elements.append(
                StructureElement(
                    label, b.translate(int(round(crop_box.x0)), int(round(crop_box.y0))), score
                )
            )
        return elements

"""Build an ML pipeline from stored job options. Tests replace ``build_pipeline`` with fakes."""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.schemas import ProcessingOptions, parse_page_ranges


def build_pipeline(options: dict[str, Any], n_pages: int | None = None):
    from ml.documents import DocumentLimits
    from ml.pipeline import PipelineConfig, TableExtractionPipeline
    from ml.preprocessing import PreprocessConfig

    s = get_settings()
    o = ProcessingOptions(**options)
    cfg = PipelineConfig(
        device=s.inference_device,
        dpi=o.dpi,
        detection_threshold=o.detection_threshold,
        structure_threshold=o.structure_threshold,
        detector=o.detector,
        ocr_engine=o.ocr_engine,
        languages=list(o.languages),
        min_confidence=o.min_confidence,
        pages=parse_page_ranges(o.pages, n_pages),
        preprocess=PreprocessConfig(
            detect_orientation=o.detect_orientation,
            deskew=o.deskew,
            perspective=o.perspective,
            denoise=o.denoise,
            contrast=o.contrast,
            adaptive_threshold=o.adaptive_threshold,
            morphology=o.morphology,
        ),
        limits=DocumentLimits(
            max_bytes=s.max_upload_bytes, max_pages=s.max_pages, max_pixels=s.max_image_pixels
        ),
    )
    return TableExtractionPipeline(cfg)


def model_version_label(options: dict[str, Any]) -> str:
    from ml.models import DETECTION_MODEL_ID, STRUCTURE_MODEL_ID

    det = options.get("detector", "tatr")
    if det == "classical":
        return "opencv-classical-v1"
    return f"{DETECTION_MODEL_ID.split('/')[-1]}+{STRUCTURE_MODEL_ID.split('/')[-1]}"

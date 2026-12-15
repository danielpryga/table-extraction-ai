"""Static, factual model descriptions plus runtime availability. No performance numbers here."""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings


def _cached(repo: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo, "config.json"), str)
    except Exception:
        return False


def list_models() -> list[dict[str, Any]]:
    from ml.models import DETECTION_MODEL_ID, STRUCTURE_MODEL_ID
    from ml.ocr import available_engines

    s = get_settings()
    eng = available_engines()
    return [
        {
            "id": DETECTION_MODEL_ID,
            "task": "table-detection",
            "family": "Table Transformer (DETR, ResNet-18)",
            "params_m": 28.8,
            "license": "MIT",
            "weights_cached": _cached(DETECTION_MODEL_ID),
            "description": "DETR-style object detector trained on PubTables-1M; classes: table, table rotated.",
            "config": {"threshold": s.detection_threshold, "device": s.inference_device},
        },
        {
            "id": STRUCTURE_MODEL_ID,
            "task": "structure-recognition",
            "family": "Table Transformer (DETR, ResNet-18)",
            "params_m": 28.8,
            "license": "MIT",
            "weights_cached": _cached(STRUCTURE_MODEL_ID),
            "description": "Predicts rows, columns, column headers, projected row headers and spanning cells; v1.1-all.",
            "config": {
                "threshold": s.structure_threshold,
                "device": s.inference_device,
                "max_side": 1000,
            },
        },
        {
            "id": "opencv-classical-v1",
            "task": "table-detection",
            "family": "Classical CV (morphology)",
            "params_m": 0,
            "license": "MIT (this project)",
            "weights_cached": True,
            "description": "Ruling-line detection with morphological opening; baseline, finds bordered tables only.",
            "config": {},
        },
        {
            "id": "native",
            "task": "ocr",
            "family": "PDF text layer (pdfium)",
            "license": "Apache-2.0/BSD-3",
            "available": True,
            "description": "Embedded text with character-level geometry; no recognition performed.",
        },
        {
            "id": "tesseract",
            "task": "ocr",
            "family": "Tesseract",
            "license": "Apache-2.0",
            "available": eng["tesseract"],
            "description": "Optional baseline; requires the tesseract binary with eng/pol language data.",
        },
        {
            "id": "paddleocr",
            "task": "ocr",
            "family": "PaddleOCR (PP-OCR)",
            "license": "Apache-2.0",
            "available": eng["paddleocr"],
            "description": "Line-level recognition; run per cell inside tables. Optional extra.",
        },
    ]

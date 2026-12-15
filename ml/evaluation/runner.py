"""Benchmark experiments. Every number is measured on this machine; nothing is estimated.

Experiments (each isolates one component by fixing the others, where possible):
  detection      classical OpenCV  vs  Table Transformer          (page image -> table boxes)
  structure      Table Transformer structure model with oracle detection and native PDF text
  ocr            OCR engines on scanned pages with oracle detection + oracle structure
  preprocessing  deskew/denoise/contrast variants, real detector + structure + one OCR engine
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np
import psutil

from ml.datasets.splits import assert_no_leakage, synthetic_seed_splits
from ml.datasets.synthetic import SynthConfig, SyntheticDocument, generate_document
from ml.evaluation import metrics as M
from ml.evaluation.oracle import GTDetector, GTRecognizer
from ml.geometry import BBox
from ml.pipeline import PipelineConfig, TableExtractionPipeline
from ml.preprocessing import PreprocessConfig

BORDERS = ("full", "horizontal", "none")
ProgressLog = Callable[[str], None]


def eval_config(i: int, **over) -> SynthConfig:
    """Deterministic variety: border style / header depth / language cycle with the index."""
    base: dict = dict(
        language="pl" if i % 4 == 3 else "en", border_style=BORDERS[i % 3],
        multilevel_header=(i % 2 == 0), row_groups=(i % 5 == 0), n_rows=(5, 10), n_cols=(3, 6),
    )  # fmt: skip
    base.update(over)
    return SynthConfig(**base)


def make_docs(
    split: str, n: int, seed_base: int = 1000, **over
) -> list[tuple[int, SyntheticDocument]]:
    sizes = {"train": 0, "val": 0, "test": n}
    seeds = synthetic_seed_splits(1000, 200, 200, seed_base)[split][: sizes.get(split, n) or n]
    return [(s, generate_document(eval_config(i, **over), s)) for i, s in enumerate(seeds)]


def dataset_info(split_sizes=(1000, 200, 200), base=1000) -> dict:
    s = synthetic_seed_splits(split_sizes[0], split_sizes[1], split_sizes[2], base_seed=base)
    assert_no_leakage(dict(s))
    return {"generator": "ml.datasets.synthetic", "base_seed": base,
            "seed_ranges": {k: [v[0], v[-1]] for k, v in s.items()}, "split_level": "document"}  # fmt: skip


def environment() -> dict:
    import torch
    import transformers

    return {
        "python": platform.python_version(), "platform": platform.platform(), "cpu": platform.processor(),
        "cpu_count": psutil.cpu_count(logical=True), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
    }  # fmt: skip


def latency_stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {"n": len(xs), "mean_s": statistics.fmean(xs), "median_s": statistics.median(xs),
            "p95_s": s[min(len(s) - 1, int(0.95 * len(s)))], "min_s": s[0], "max_s": s[-1]}  # fmt: skip


def histogram(xs: list[float], bins: int = 10, lo: float = 0.0, hi: float = 1.0) -> dict:
    counts, edges = np.histogram(xs, bins=bins, range=(lo, hi))
    return {"edges": [round(float(e), 3) for e in edges], "counts": [int(c) for c in counts]}


def gt_cells(table) -> list[dict]:
    return [
        {
            "row": c.row,
            "col": c.col,
            "row_span": c.row_span,
            "col_span": c.col_span,
            "text": c.text,
            "bbox": c.bbox,
        }
        for c in table.cells
    ]


def pred_cells(table) -> list[dict]:
    return [
        {
            "row": c.row,
            "col": c.col,
            "row_span": c.row_span,
            "col_span": c.col_span,
            "text": c.text,
            "bbox": c.bbox.to_list(),
        }
        for c in table.cells
    ]


def _mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


# --------------------------------------------------------------------------------- detection


def run_detection(n: int = 30, log: ProgressLog = print) -> dict:
    from ml.models import TableDetector
    from ml.models.classical import ClassicalTableDetector

    docs = make_docs("test", n, rotation_deg=0.0)
    methods: dict[str, Any] = {
        "classical_opencv": ClassicalTableDetector(),
        "table_transformer": TableDetector(),
    }
    out: dict = {"n_documents": len(docs), "iou_threshold": 0.5, "methods": {}}
    methods["table_transformer"].detect(
        docs[0][1].image
    )  # warm-up (model load excluded from latency)
    for name, det in methods.items():
        per_image, lat, scores = [], [], []
        by_style: dict[str, list] = {b: [] for b in BORDERS}
        for s, doc in docs:
            t0 = time.perf_counter()
            dets = det.detect(doc.image)
            lat.append(time.perf_counter() - t0)
            gts = [BBox.from_any(t.bbox) for t in doc.tables]
            item = ([(d.bbox, d.score) for d in dets], gts)
            per_image.append(item)
            scores += [d.score for d in dets]
            by_style[doc.tables[0].border_style].append(item)
            log(f"  detection {name} seed={s} -> {len(dets)} det")
        sc = M.detection_scores(per_image, 0.5)
        out["methods"][name] = {
            **asdict(sc),
            "ap50": M.average_precision(per_image, 0.5), "map_50_95": M.mean_ap(per_image),
            "latency": latency_stats(lat), "score_histogram": histogram(scores),
            "by_border_style": {b: asdict(M.detection_scores(v, 0.5)) for b, v in by_style.items() if v},
        }  # fmt: skip
    return out


# --------------------------------------------------------------------------------- structure


def run_structure(n: int = 30, log: ProgressLog = print) -> dict:
    from ml.models import TableStructureRecognizer

    docs = make_docs("test", n)
    rec = TableStructureRecognizer()
    rows: list[dict[str, Any]] = []
    rec.recognize(docs[0][1].image, BBox.from_any(docs[0][1].tables[0].bbox))  # warm-up
    for s, doc in docs:
        cfg = PipelineConfig(languages=[doc.meta["config"]["language"]])
        pipe = TableExtractionPipeline(cfg, GTDetector(doc), rec)
        t0 = time.perf_counter()
        res = pipe.process_document(doc.pdf_bytes)
        dt = time.perf_counter() - t0
        gt, pt = doc.tables[0], res.pages[0].tables[0]
        g, p = gt_cells(gt), pred_cells(pt)
        # Predicted bboxes live in the same pixel space as GT (native PDF, no geometric change).
        shape_g, shape_p = (gt.n_rows, gt.n_cols), (pt.n_rows, pt.n_cols)
        has_span = any(c["row_span"] > 1 or c["col_span"] > 1 for c in g)
        rows.append({
            "seed": s, "border": gt.border_style, "merged": has_span, "latency_s": dt,
            "teds": M.teds(p, pt.n_rows, g, gt.n_rows), "grits_top": M.grits_top(p, shape_p, g, shape_g),
            "grits_con": M.grits_con(p, shape_p, g, shape_g), "grits_loc": M.grits_loc(p, shape_p, g, shape_g),
            "cell_acc": M.cell_accuracy(p, g), "cell_acc_no_span": M.cell_accuracy(p, g, require_span=False),
            "exact": M.exact_table_match(p, shape_p, g, shape_g), "shape_ok": shape_g == shape_p,
            "header_rows_ok": gt.header_rows == pt.header_rows,
        })  # fmt: skip
        log(f"  structure seed={s} teds={rows[-1]['teds']:.3f} shape_ok={rows[-1]['shape_ok']}")

    def agg(sel):
        r = [x for x in rows if sel(x)]
        keys = (
            "teds",
            "grits_top",
            "grits_con",
            "grits_loc",
            "cell_acc",
            "cell_acc_no_span",
            "exact",
            "shape_ok",
            "header_rows_ok",
        )
        return {"n": len(r), **{k: _mean(float(x[k]) for x in r) for k in keys}} if r else {"n": 0}

    return {
        "n_documents": len(rows), "model": "microsoft/table-transformer-structure-recognition-v1.1-all",
        "text_source": "native PDF text (isolates structure from OCR)", "overall": agg(lambda x: True),
        "by_border_style": {b: agg(lambda x, b=b: x["border"] == b) for b in BORDERS},
        "by_merged_cells": {"with_spans": agg(lambda x: x["merged"]), "without_spans": agg(lambda x: not x["merged"])},
        "latency": latency_stats([x["latency_s"] for x in rows]),
        "per_document": rows,
    }  # fmt: skip


# --------------------------------------------------------------------------------- ocr


def _ocr_engine(name: str):
    from ml.ocr import get_ocr_engine
    from ml.ocr.base import OCRUnavailableError

    try:
        return get_ocr_engine(name), None
    except (OCRUnavailableError, ImportError) as exc:
        return None, str(exc)


def run_ocr(n: int = 8, engines=("paddleocr", "tesseract"), log: ProgressLog = print) -> dict:
    docs = make_docs(
        "test",
        n,
        scanned=True,
        dpi=150,
        blur=0.5,
        noise_std=5.0,
        jpeg_quality=75,
        border_style="full",
    )
    out: dict = {"n_documents": len(docs), "conditions": "scanned, 150 dpi, blur 0.5, noise std 5, JPEG q75, oracle detection+structure", "engines": {}}  # fmt: skip
    pre = PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=None)
    for name in engines:
        engine, err = _ocr_engine(name)
        if engine is None:
            out["engines"][name] = {"status": "unavailable", "reason": err}
            log(f"  ocr {name}: unavailable ({err})")
            continue
        cers, wers, accs, lat = [], [], [], []
        conf_ok: list[float] = []
        conf_bad: list[float] = []
        for s, doc in docs:
            cfg = PipelineConfig(
                languages=[doc.meta["config"]["language"]], dpi=150, preprocess=pre, ocr_engine=name
            )
            pipe = TableExtractionPipeline(cfg, GTDetector(doc), GTRecognizer(doc), ocr=engine)
            t0 = time.perf_counter()
            res = pipe.process_document(doc.pdf_bytes)
            lat.append(time.perf_counter() - t0)
            gt, pt = doc.tables[0], res.pages[0].tables[0]
            pred = {(c.row, c.col): c for c in pt.cells}
            for c in gt.cells:
                if not c.text:
                    continue
                pc = pred.get((c.row, c.col))
                text = pc.text if pc else ""
                cers.append(M.cer(M.norm_text(c.text), M.norm_text(text)))
                wers.append(M.wer(c.text, text))
                ok = M.norm_text(text) == M.norm_text(c.text)
                accs.append(float(ok))
                if pc and pc.word_count:
                    (conf_ok if ok else conf_bad).append(pc.confidence)
            log(f"  ocr {name} seed={s} cell_acc={np.mean(accs[-len(gt.cells) :]):.3f}")
        out["engines"][name] = {
            "status": "ok", "n_cells": len(accs), "cer": _mean(cers), "wer": _mean(wers), "cell_exact_match": _mean(accs),
            "mean_confidence_correct": _mean(conf_ok), "mean_confidence_incorrect": _mean(conf_bad),
            "n_incorrect": len(conf_bad), "latency_per_document": latency_stats(lat),
        }  # fmt: skip
    # upper bound: embedded text of the *native* version of the same pages
    return out


# --------------------------------------------------------------------------------- preprocessing

PRE_VARIANTS = {
    "none": PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=None),
    "deskew": PreprocessConfig(detect_orientation=False, deskew=True, target_dpi=None),
    "deskew+median": PreprocessConfig(detect_orientation=False, deskew=True, target_dpi=None, denoise="median"),
    "deskew+contrast": PreprocessConfig(detect_orientation=False, deskew=True, target_dpi=None, contrast=True),
}  # fmt: skip


def run_preprocessing(n: int = 8, engine: str = "paddleocr", log: ProgressLog = print) -> dict:
    eng, err = _ocr_engine(engine)
    if eng is None:
        return {"status": "unavailable", "reason": err}
    docs = [(s, d) for s, d in make_docs("test", n, scanned=True, dpi=150, rotation_deg=2.5, blur=0.6, noise_std=10.0,
                                         jpeg_quality=60, border_style="full", multilevel_header=False, row_groups=False)]  # fmt: skip
    out: dict = {"n_documents": len(docs), "engine": engine, "conditions": "scanned 150 dpi, rotation 2.5 deg, blur 0.6, noise std 10, JPEG q60; real detector + structure", "variants": {}}  # fmt: skip
    for vname, pre in PRE_VARIANTS.items():
        accs, cers, shape_ok, lat = [], [], [], []
        for s, doc in docs:
            cfg = PipelineConfig(languages=["en"], dpi=150, preprocess=pre, ocr_engine=engine)
            t0 = time.perf_counter()
            res = TableExtractionPipeline(cfg, ocr=eng).process_document(doc.pdf_bytes)
            lat.append(time.perf_counter() - t0)
            gt = doc.tables[0]
            tabs = res.pages[0].tables
            pt = max(tabs, key=lambda t: t.n_rows * t.n_cols) if tabs else None
            shape_ok.append(
                float(pt is not None and (pt.n_rows, pt.n_cols) == (gt.n_rows, gt.n_cols))
            )
            pred = {(c.row, c.col): c for c in pt.cells} if pt else {}
            for c in gt.cells:
                if not c.text:
                    continue
                text = pred[(c.row, c.col)].text if (c.row, c.col) in pred else ""
                accs.append(float(M.norm_text(text) == M.norm_text(c.text)))
                cers.append(M.cer(M.norm_text(c.text), M.norm_text(text)))
            log(f"  preprocessing {vname} seed={s} shape_ok={shape_ok[-1]}")
        out["variants"][vname] = {"cell_exact_match": _mean(accs), "cer": _mean(cers), "table_shape_correct": _mean(shape_ok),
                                  "latency_per_document": latency_stats(lat), "config": pre.to_dict()}  # fmt: skip
    return out

"""Real-data benchmark on a seeded subset of PubTables-1M (structure, validation split).

Prepare the data first:  python scripts/prepare_pubtables_subset.py --n 300

Stages (each writes/merges into benchmarks/reports/real-pubtables1m.json):
  structure  Table Transformer structure model on table crops, native (dataset) words as text,
             with a score-threshold sweep; per-slice scores (merged cells, multi-level header,
             ruling style, size); latency and memory; visual error analysis images.
  detection  TATR detector and the classical OpenCV detector on the same table crops.
  ocr        Tesseract and PaddleOCR on the table images with oracle structure (run where the engines
             are installed: the table-extraction-ai-test image).

Ground truth cells are derived from the dataset's row/column/spanning-cell/header annotations and
its word boxes with this project's own reconstruction code (``ml.reconstruction``), the same code
that turns predictions into cells. This isolates model errors from reconstruction conventions but
is NOT the official PubTables-1M canonical cell list.

CAVEAT: Table Transformer was trained on PubTables-1M, so scores here must not be read as
independent generalisation (see benchmarks/RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation import metrics as M  # noqa: E402
from ml.evaluation import runner as R  # noqa: E402
from ml.geometry import BBox  # noqa: E402
from ml.reconstruction import assign_words, build_grid  # noqa: E402
from ml.types import Detection, StructureElement, Word  # noqa: E402

DATA = ROOT / "data" / "benchmarks" / "pubtables1m-val-subset"
OUT = ROOT / "benchmarks" / "reports" / "real-pubtables1m.json"
ERR_DIR = ROOT / "benchmarks" / "reports" / "real-error-analysis"
THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_T = 0.6
STRUCT_LABELS = {
    "table row", "table column", "table column header", "table projected row header", "table spanning cell",
}  # fmt: skip


# ----------------------------------------------------------------------------- data


def load_sample(sid: str) -> dict:
    root = ET.parse(DATA / "annotations" / f"{sid}.xml").getroot()  # noqa: S314  # nosec B314 - local, pinned, licensed dataset
    objs = []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        assert bb is not None
        box = BBox(*(float(bb.findtext(k) or 0) for k in ("xmin", "ymin", "xmax", "ymax")))
        objs.append((o.findtext("name") or "", box))
    words = [
        Word(w["text"], BBox.from_any(w["bbox"]), 1.0, "native")
        for w in json.loads((DATA / "words" / f"{sid}_words.json").read_text(encoding="utf-8"))
        if w["text"].strip()
    ]
    table_box = next(b for n, b in objs if n == "table")
    return {
        "id": sid, "image_path": DATA / "images" / f"{sid}.jpg", "objs": objs, "words": words,
        "table_box": table_box,
    }  # fmt: skip


def gt_table(s: dict):
    els = [StructureElement(n, b, 1.0) for n, b in s["objs"] if n in STRUCT_LABELS]
    t = build_grid(els, s["table_box"], 0, 1.0)
    assign_words(t, s["words"], min_confidence=0.0)
    return t


def ruling_style(image: Image.Image) -> str:
    """Heuristic: count long horizontal/vertical ruling lines. full grid | horizontal rules | no rules."""
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    def n_lines(kernel_shape, axis):
        opened = cv2.morphologyEx(
            ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_shape)
        )
        prof = (opened > 0).sum(axis=axis) > 0
        starts = int(np.sum(prof[1:] & ~prof[:-1]) + int(prof[0]))
        return starts

    n_h = n_lines((max(15, int(0.6 * w)), 1), 1)
    n_v = n_lines((1, max(15, int(0.6 * h))), 0)
    if n_v >= 2 and n_h >= 3:
        return "full grid"
    if n_h >= 2 and n_v < 2:
        return "horizontal rules"
    return "no rules"


def cells_of(t) -> list[dict]:
    return R.pred_cells(t)


def score(pt, gt, full: bool = True) -> dict:
    p, g = cells_of(pt), cells_of(gt)
    sp, sg = (pt.n_rows, pt.n_cols), (gt.n_rows, gt.n_cols)
    if not p:
        return {"teds": 0.0, "grits_top": 0.0, "grits_con": 0.0, "grits_loc": 0.0, "cell_acc": 0.0,
                "cell_acc_no_span": 0.0, "exact": False, "shape_ok": sp == sg,
                "header_rows_ok": pt.header_rows == gt.header_rows,
                "row_err": abs(pt.n_rows - gt.n_rows), "col_err": abs(pt.n_cols - gt.n_cols)}  # fmt: skip
    grits = (
        {"grits_top": M.grits_top(p, sp, g, sg), "grits_con": M.grits_con(p, sp, g, sg), "grits_loc": M.grits_loc(p, sp, g, sg)}
        if full else {}
    )  # fmt: skip
    return {
        "teds": M.teds(p, pt.n_rows, g, gt.n_rows), **grits,
        "cell_acc": M.cell_accuracy(p, g), "cell_acc_no_span": M.cell_accuracy(p, g, require_span=False),
        "exact": M.exact_table_match(p, sp, g, sg), "shape_ok": sp == sg,
        "header_rows_ok": pt.header_rows == gt.header_rows,
        "row_err": abs(pt.n_rows - gt.n_rows), "col_err": abs(pt.n_cols - gt.n_cols),
    }  # fmt: skip


KEYS = ("teds", "grits_top", "grits_con", "grits_loc", "cell_acc", "cell_acc_no_span", "exact", "shape_ok", "header_rows_ok", "row_err", "col_err")  # fmt: skip


def agg(rows: list[dict]) -> dict:
    keys = [k for k in KEYS if rows and k in rows[0]]
    return (
        {"n": len(rows), **{k: R._mean(float(r[k]) for r in rows) for k in keys}}
        if rows
        else {"n": 0}
    )


def slices(meta: dict) -> dict[str, bool]:
    return {
        "with_merged_cells": meta["merged"], "without_merged_cells": not meta["merged"],
        "multi_level_header": meta["header_rows"] >= 2, "single_header_row": meta["header_rows"] == 1,
        **{f"rules: {st}": meta["style"] == st for st in ("full grid", "horizontal rules", "no rules")},
        "large (>= 80 cells)": meta["n_cells"] >= 80,
        "small (< 80 cells)": meta["n_cells"] < 80,
    }  # fmt: skip


# ----------------------------------------------------------------------------- stages


def stage_structure(ids: list[str], log) -> dict:
    from ml.models import TableStructureRecognizer

    rec = TableStructureRecognizer(
        threshold=0.05
    )  # one pass at a low threshold, filtered per sweep value
    proc = psutil.Process()
    rss0 = proc.memory_info().rss / 2**20
    per: list[dict] = []
    first = load_sample(ids[0])
    rec.recognize(Image.open(first["image_path"]).convert("RGB"), first["table_box"])  # warm-up
    peak = rss0
    for k, sid in enumerate(ids):
        s = load_sample(sid)
        img = Image.open(s["image_path"]).convert("RGB")
        gt = gt_table(s)
        t0 = time.perf_counter()
        els = rec.recognize(img, s["table_box"])
        lat = time.perf_counter() - t0
        peak = max(peak, proc.memory_info().rss / 2**20)
        meta = {
            "id": sid, "latency_s": lat, "style": ruling_style(img), "n_cells": len(gt.cells),
            "merged": any(c.row_span > 1 or c.col_span > 1 for c in gt.cells),
            "header_rows": gt.header_rows, "gt_shape": [gt.n_rows, gt.n_cols], "image_size": list(img.size),
        }  # fmt: skip
        by_t = {}
        for t in THRESHOLDS:
            pt = build_grid([e for e in els if e.score >= t], s["table_box"], 0, 1.0)
            assign_words(pt, s["words"], min_confidence=0.0)
            by_t[str(t)] = score(
                pt, gt, full=(t == DEFAULT_T)
            )  # GriTS only at the default threshold (slow)
            if t == DEFAULT_T:
                meta["pred_shape"] = [pt.n_rows, pt.n_cols]
        per.append({**meta, "scores": by_t})
        if k % 25 == 0:
            log(
                f"  structure {k + 1}/{len(ids)} teds@{DEFAULT_T}={by_t[str(DEFAULT_T)]['teds']:.3f}"
            )

    def table_for(t: float) -> dict:
        out = {"overall": agg([p["scores"][str(t)] for p in per])}
        names = sorted(slices(per[0]))
        out["slices"] = {n: agg([p["scores"][str(t)] for p in per if slices(p)[n]]) for n in names}
        return out

    return {
        "n_tables": len(per), "default_threshold": DEFAULT_T,
        "model": "microsoft/table-transformer-structure-recognition-v1.1-all",
        "text_source": "dataset word boxes (isolates structure from OCR)",
        "default": table_for(DEFAULT_T),
        "threshold_sweep": {str(t): table_for(t)["overall"] for t in THRESHOLDS},
        "sweep_by_ruling": {str(t): {n: v for n, v in table_for(t)["slices"].items() if n.startswith("rules")} for t in THRESHOLDS},
        "latency": R.latency_stats([p["latency_s"] for p in per]),
        "memory": {"rss_before_mb": rss0, "rss_peak_mb": peak},
        "per_table": per,
    }  # fmt: skip


def stage_detection(ids: list[str], log) -> dict:
    from ml.models import TableDetector
    from ml.models.classical import ClassicalTableDetector

    detectors = {"tatr": TableDetector(threshold=0.5), "classical": ClassicalTableDetector()}
    out: dict = {"n_images": len(ids), "note": "Images are table crops (one table each): an easy setting, not page-level detection.", "detectors": {}}  # fmt: skip
    per_det: dict[str, list] = {n: [] for n in detectors}
    lat: dict[str, list[float]] = {n: [] for n in detectors}
    styles = []
    for sid in ids:
        s = load_sample(sid)
        img = Image.open(s["image_path"]).convert("RGB")
        styles.append(ruling_style(img))
        for n, d in detectors.items():
            t0 = time.perf_counter()
            dets: list[Detection] = d.detect(img)
            lat[n].append(time.perf_counter() - t0)
            per_det[n].append(([(x.bbox, x.score) for x in dets], [s["table_box"]]))
    for n in detectors:
        sc = M.detection_scores(per_det[n], 0.5)
        out["detectors"][n] = {
            "precision": sc.precision, "recall": sc.recall, "f1": sc.f1, "mean_iou": sc.mean_iou,
            "ap50": M.average_precision(per_det[n], 0.5), "map_50_95": M.mean_ap(per_det[n]),
            "latency": R.latency_stats(lat[n]),
            "recall_by_ruling": {
                st: M.detection_scores([x for x, sty in zip(per_det[n], styles, strict=True) if sty == st], 0.5).recall
                for st in sorted(set(styles))
            },
        }  # fmt: skip
    out["ruling_counts"] = {st: styles.count(st) for st in sorted(set(styles))}
    log(
        f"  detection done: {json.dumps({n: round(v['recall'], 3) for n, v in out['detectors'].items()})}"
    )
    return out


class _FixedDetector:
    def __init__(self, box: BBox) -> None:
        self.box = box

    def detect(self, image):
        return [Detection(self.box, 0.99)]


class _FixedRecognizer:
    def __init__(self, els: list[StructureElement]) -> None:
        self.els = els

    def recognize(self, image, table_bbox):
        return self.els


def stage_ocr(ids: list[str], engines: list[str], log) -> dict:
    from ml.ocr import get_ocr_engine
    from ml.ocr.base import OCRUnavailableError
    from ml.pipeline import PipelineConfig, TableExtractionPipeline
    from ml.preprocessing import PreprocessConfig

    pre = PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=None)
    out: dict = {"n_tables": len(ids), "conditions": "dataset table crops (JPEG), oracle detection and structure, English", "engines": {}}  # fmt: skip
    for name in engines:
        try:
            eng = get_ocr_engine(name)
        except (OCRUnavailableError, ImportError) as exc:
            out["engines"][name] = {"status": "unavailable", "reason": str(exc)}
            continue
        cers, wers, ok, lat, conf, hit = [], [], [], [], [], []
        for k, sid in enumerate(ids):
            s = load_sample(sid)
            gt = gt_table(s)
            els = [StructureElement(n, b, 0.99) for n, b in s["objs"] if n in STRUCT_LABELS]
            cfg = PipelineConfig(languages=["en"], dpi=72, preprocess=pre, ocr_engine=name)
            pipe = TableExtractionPipeline(
                cfg, _FixedDetector(s["table_box"]), _FixedRecognizer(els), ocr=eng
            )
            t0 = time.perf_counter()
            res = pipe.process_document(s["image_path"].read_bytes())
            lat.append(time.perf_counter() - t0)
            pt = res.pages[0].tables[0]
            pred = {(c.row, c.col): c for c in pt.cells}
            for c in gt.cells:
                if not c.text:
                    continue
                pc = pred.get((c.row, c.col))
                text = pc.text if pc else ""
                cers.append(M.cer(M.norm_text(c.text), M.norm_text(text)))
                wers.append(M.wer(c.text, text))
                ok.append(float(M.norm_text(text) == M.norm_text(c.text)))
                if pc and pc.word_count:
                    conf.append(pc.confidence)
                    hit.append(ok[-1])
            if k % 10 == 0:
                log(f"  ocr {name} {k + 1}/{len(ids)} cell-exact so far {np.mean(ok):.3f}")
        e, rel = (None, [])
        if conf:
            from benchmarks.run_ocr_comparison import ece

            e, rel = ece(conf, hit)
        out["engines"][name] = {
            "status": "ok", "n_cells": len(ok), "cer": R._mean(cers), "wer": R._mean(wers),
            "cell_exact_match": R._mean(ok), "latency_per_table": R.latency_stats(lat),
            "calibration": {"ece": e, "mean_confidence_correct": R._mean([c for c, o in zip(conf, hit, strict=True) if o]),
                            "mean_confidence_incorrect": R._mean([c for c, o in zip(conf, hit, strict=True) if not o]),
                            "reliability": rel},
        }  # fmt: skip
    return out


# ----------------------------------------------------------------------------- error analysis


def draw_errors(ids: list[str], per: list[dict], n_worst: int = 6, n_best: int = 2) -> list[dict]:
    """Side by side: ground-truth cells (green) vs predicted cells (red). Saves a few JPEGs."""
    from ml.models import TableStructureRecognizer

    rec = TableStructureRecognizer(threshold=DEFAULT_T)
    ranked = sorted(per, key=lambda p: p["scores"][str(DEFAULT_T)]["teds"])
    pick = ranked[:n_worst] + ranked[-n_best:]
    ERR_DIR.mkdir(parents=True, exist_ok=True)
    for old in ERR_DIR.glob("*.jpg"):
        old.unlink()
    saved = []
    for rank, p in enumerate(pick):
        s = load_sample(p["id"])
        img = Image.open(s["image_path"]).convert("RGB")
        gt = gt_table(s)
        pt = build_grid(rec.recognize(img, s["table_box"]), s["table_box"], 0, 1.0)
        assign_words(pt, s["words"], min_confidence=0.0)
        panels = []
        for tbl, colour, title in (
            (gt, (0, 150, 0), "ground truth"),
            (pt, (220, 30, 30), "prediction"),
        ):
            im = img.copy()
            d = ImageDraw.Draw(im)
            for c in tbl.cells:
                b = c.bbox
                d.rectangle(
                    [b.x0, b.y0, b.x1, b.y1],
                    outline=colour,
                    width=2 if (c.row_span > 1 or c.col_span > 1) else 1,
                )
            d.rectangle([0, 0, 150, 14], fill=(255, 255, 255))
            d.text((3, 1), f"{title}: {tbl.n_rows}x{tbl.n_cols}", fill=colour)
            panels.append(im)
        canvas = Image.new("RGB", (img.width * 2 + 8, img.height), "white")
        canvas.paste(panels[0], (0, 0))
        canvas.paste(panels[1], (img.width + 8, 0))
        scale = min(1.0, 1400 / canvas.width)
        if scale < 1:
            canvas = canvas.resize(
                (int(canvas.width * scale), int(canvas.height * scale)), Image.Resampling.LANCZOS
            )
        name = f"{'worst' if rank < n_worst else 'best'}-{p['id']}.jpg"
        canvas.save(ERR_DIR / name, quality=80, optimize=True)
        saved.append({"file": name, "id": p["id"], "teds": p["scores"][str(DEFAULT_T)]["teds"],
                      "gt_shape": p["gt_shape"], "pred_shape": p["pred_shape"], "style": p["style"]})  # fmt: skip
    return saved


# ----------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--stages",
        nargs="+",
        default=["structure", "detection"],
        choices=["structure", "detection", "ocr"],
    )
    ap.add_argument("--n-ocr", type=int, default=40)
    ap.add_argument("--ocr-engines", nargs="+", default=["tesseract", "paddleocr"])
    ap.add_argument(
        "--limit", type=int, help="use only the first N ids of the manifest (smoke test)"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    ids = manifest["ids"][: a.limit] if a.limit else manifest["ids"]
    result = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    result.update({
        "dataset": {k: manifest[k] for k in ("dataset", "revision", "license", "split", "seed", "n_available", "n_selected")},
        "environment": R.environment(),
        "overlap_notice": "Table Transformer was trained on PubTables-1M; this validation split comes from the same corpus and distribution. "
        "Whether any of these tables were seen in training cannot be verified here, so results are NOT independent generalisation.",
        "models": {"structure": "microsoft/table-transformer-structure-recognition-v1.1-all", "detection": "microsoft/table-transformer-detection"},
    })  # fmt: skip
    from ml.models.tatr import PINNED_REVISIONS

    result["model_revisions"] = dict(PINNED_REVISIONS)
    for st in a.stages:
        log(f"== {st}")
        if st == "structure":
            result["structure"] = stage_structure(ids, log)
            result["error_analysis"] = draw_errors(ids, result["structure"]["per_table"])
        elif st == "detection":
            result["detection"] = stage_detection(ids, log)
        else:
            sub = sorted(random.Random(manifest["seed"]).sample(ids, min(a.n_ocr, len(ids))))  # noqa: S311
            result["ocr"] = stage_ocr(sub, a.ocr_engines, log)
            result["ocr"]["sample_ids"] = sub
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

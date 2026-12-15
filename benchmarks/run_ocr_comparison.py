"""OCR comparison on synthetic English and Polish tables: native PDF text vs Tesseract vs PaddleOCR.

Detection and structure are oracle (ground truth) so only text recognition is measured.
Reports per language: CER, WER, cell exact match, latency, confidence calibration, and a
character-level breakdown of Polish diacritic errors. Run it where the engines are installed
(the ``table-extraction-ai-test`` image, see docs/development/TESTING.md).

    python benchmarks/run_ocr_comparison.py --n 12 --out benchmarks/results/ocr-comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.evaluation import metrics as M  # noqa: E402
from ml.evaluation import runner as R  # noqa: E402
from ml.evaluation.oracle import GTDetector, GTRecognizer  # noqa: E402
from ml.ocr import get_ocr_engine  # noqa: E402
from ml.ocr.base import OCRUnavailableError  # noqa: E402
from ml.pipeline import PipelineConfig, TableExtractionPipeline  # noqa: E402
from ml.preprocessing import PreprocessConfig  # noqa: E402

PL_CHARS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
PRE = PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=None)
# (label, engine, languages passed to the engine, scanned input?)
VARIANTS = [
    ("native", "native", None, False, {}),
    ("tesseract[eng]", "tesseract", ["en"], True, {}),
    ("tesseract[pol]", "tesseract", ["pl"], True, {}),
    ("tesseract[en,pl] (default: pol model)", "tesseract", ["en", "pl"], True, {}),
    ("tesseract[eng+pol joined]", "tesseract", ["en", "pl"], True, {"combine_languages": True}),
    ("tesseract[en,pl] psm6", "tesseract", ["en", "pl"], True, {"psm": 6}),
    ("paddleocr[en]", "paddleocr", ["en"], True, {}),
    ("paddleocr[pl]", "paddleocr", ["pl"], True, {}),
]


def ece(conf: list[float], ok: list[float], bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and per-bin reliability table."""
    c, o = np.asarray(conf), np.asarray(ok)
    rows, err = [], 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        hi = lo + 1 / bins
        m = (c >= lo) & ((c < hi) | (hi >= 1.0))
        if m.any():
            gap = abs(float(c[m].mean()) - float(o[m].mean()))
            err += gap * m.sum() / len(c)
            rows.append({"bin": [round(lo, 2), round(hi, 2)], "n": int(m.sum()), "mean_confidence": float(c[m].mean()), "accuracy": float(o[m].mean())})  # fmt: skip
    return float(err), rows


def diacritic_errors(pairs: list[tuple[str, str]]) -> dict:
    """What each Polish letter in the ground truth became in the OCR output."""
    seen: Counter = Counter()
    wrong: Counter = Counter()
    for gt, pred in pairs:
        sm = SequenceMatcher(None, gt, pred, autojunk=False)
        for ch in gt:
            if ch in PL_CHARS:
                seen[ch] += 1
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("replace", "delete"):
                for off, k in enumerate(range(i1, i2)):
                    if gt[k] in PL_CHARS:
                        got = pred[j1 + off] if tag == "replace" and j1 + off < j2 else "∅"
                        wrong[f"{gt[k]}→{got}"] += 1
    total, bad = sum(seen.values()), sum(wrong.values())
    return {"diacritic_chars": total, "diacritic_errors": bad,
            "diacritic_accuracy": (1 - bad / total) if total else None,
            "top_confusions": wrong.most_common(10)}  # fmt: skip


def evaluate(label, engine_name, langs, scanned, language, n, log, kw):
    docs = R.make_docs(
        "test", n, scanned=scanned, dpi=150, blur=0.5 if scanned else 0.0,
        noise_std=5.0 if scanned else 0.0, jpeg_quality=75 if scanned else 95,
        border_style="full", language=language,
    )  # fmt: skip
    try:
        engine = get_ocr_engine(engine_name, **kw)
    except (OCRUnavailableError, ImportError) as exc:
        return {"status": "unavailable", "reason": str(exc)}
    cers, wers, ok, lat, pairs = [], [], [], [], []
    cal_conf: list[float] = []
    cal_ok: list[float] = []
    for s, doc in docs:
        cfg = PipelineConfig(
            languages=langs or [language], dpi=150, preprocess=PRE, ocr_engine=engine_name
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
            match = M.norm_text(text) == M.norm_text(c.text)
            ok.append(float(match))
            if pc and pc.word_count:
                cal_conf.append(pc.confidence)
                cal_ok.append(float(match))
            pairs.append((M.norm_text(c.text), M.norm_text(text)))
        log(f"  {label:20s} {language} seed={s} running cell-exact={np.mean(ok):.3f}")
    out = {
        "status": "ok", "n_documents": len(docs), "n_cells": len(ok),
        "cer": R._mean(cers), "wer": R._mean(wers), "cell_exact_match": R._mean(ok),
        "latency_per_document": R.latency_stats(lat),
    }  # fmt: skip
    if cal_conf:
        e, table = ece(cal_conf, cal_ok)
        right = [c for c, o in zip(cal_conf, cal_ok, strict=True) if o]
        wrong = [c for c, o in zip(cal_conf, cal_ok, strict=True) if not o]
        out["calibration"] = {
            "ece": e, "n_cells_with_confidence": len(cal_conf),
            "mean_confidence_correct": R._mean(right), "mean_confidence_incorrect": R._mean(wrong),
            "reliability": table,
        }  # fmt: skip
    if language == "pl":
        out["diacritics"] = diacritic_errors(pairs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12, help="documents per language")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "benchmarks" / "results" / "ocr-comparison.json"
    )
    ap.add_argument(
        "--only", nargs="+", help="run only variants whose label starts with one of these"
    )
    ap.add_argument("--merge", action="store_true", help="update an existing --out file in place")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    result: dict = {
        "environment": R.environment(), "n_per_language": args.n,
        "conditions": "synthetic tables, oracle detection+structure; scanned input: 150 dpi, blur 0.5, noise std 5, JPEG q75; native: embedded text",
        "dataset": R.dataset_info(), "results": {},
    }  # fmt: skip
    if args.merge and args.out.exists():
        result = json.loads(args.out.read_text(encoding="utf-8"))
        result["results"] = {k: dict(v) for k, v in result["results"].items()}
    for language in ("en", "pl"):
        for label, eng, langs, scanned, kw in VARIANTS:
            if args.only and not label.startswith(tuple(args.only)):
                continue
            log(f"== {language} / {label}")
            r = evaluate(label, eng, langs, scanned, language, args.n, log, kw)
            result["results"].setdefault(language, {})[label] = r
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

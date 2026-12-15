"""Controlled structure-recognition experiments on real tables (PubTables-1M subset) against the baseline.

Every variant is scored on the same tables with the same ground truth and the same text, and compared
with the preserved baseline (v1.1-all, threshold 0.6, current post-processing) by a paired bootstrap on
per-table TEDS. Tunable choices are selected on half A of the tables and judged on the held-out half B
(random split with a fixed seed), so a variant cannot win by overfitting the evaluation tables.

    python benchmarks/run_structure_experiments.py                # about 10-20 min on CPU
Writes benchmarks/reports/structure-experiments.json. Predictions are cached in data/benchmarks/cache/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_real_benchmark as RB  # noqa: E402

from ml.evaluation import metrics as M  # noqa: E402
from ml.geometry import BBox  # noqa: E402
from ml.reconstruction import assign_words, build_grid  # noqa: E402
from ml.types import StructureElement  # noqa: E402

OUT = ROOT / "benchmarks" / "reports" / "structure-experiments.json"
CACHE = ROOT / "data" / "benchmarks" / "cache"
MODELS = {
    "v1.1-all (baseline)": ("microsoft/table-transformer-structure-recognition-v1.1-all", "7587a7ef111d9dcbf8ac695f1376ab7014340a0c"),
    "v1.1-pub": ("microsoft/table-transformer-structure-recognition-v1.1-pub", "372e205368a9b7bd1b9fdcf906c1350999d48939"),
    "v1.0": ("microsoft/table-transformer-structure-recognition", "f4d4bdc85c3fe4b1fa49658882a5d38bbdd0f343"),
}  # fmt: skip
BASE_T = 0.6


def predict(
    ids: list[str], model_id: str, revision: str, tag: str, log
) -> dict[str, list[StructureElement]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}.json"
    if f.exists():
        cached = {
            k: [StructureElement(lbl, BBox(*box), sc) for lbl, box, sc in v]
            for k, v in json.loads(f.read_text(encoding="utf-8")).items()
        }
        if set(ids) <= set(cached):
            return cached
    from ml.models import TableStructureRecognizer

    rec = TableStructureRecognizer(threshold=0.05, model_id=model_id, revision=revision)
    out = {}
    for k, sid in enumerate(ids):
        s = RB.load_sample(sid)
        out[sid] = rec.recognize(Image.open(s["image_path"]).convert("RGB"), s["table_box"])
        if k % 50 == 0:
            log(f"  predict {tag} {k + 1}/{len(ids)}")
    f.write_text(
        json.dumps({k: [[e.label, e.bbox.to_list(), e.score] for e in v] for k, v in out.items()}),
        encoding="utf-8",
    )
    return out


# ------------------------------------------------------------------------- variants


def filt(els, tr=BASE_T, tc=BASE_T, ts=BASE_T, th=BASE_T, tp=BASE_T):
    thr = {
        "table row": tr,
        "table column": tc,
        "table spanning cell": ts,
        "table column header": th,
        "table projected row header": tp,
    }
    return [e for e in els if e.label in thr and e.score >= thr[e.label]]  # fmt: skip


def _valley(profile: np.ndarray, centre: int, radius: int) -> int | None:
    """Centre of the nearest whitespace run (zero occupancy) within ``radius`` of ``centre``."""
    lo, hi = max(0, centre - radius), min(len(profile) - 1, centre + radius)
    best = None
    i = lo
    while i <= hi:
        if profile[i] == 0:
            j = i
            while j + 1 <= hi and profile[j + 1] == 0:
                j += 1
            c = (i + j) // 2
            if best is None or abs(c - centre) < abs(best - centre):
                best = c
            i = j + 1
        else:
            i += 1
    return best


def snap(
    els: list[StructureElement], words, axis: str, max_shift: float = 0.35
) -> list[StructureElement]:
    """Move the shared edge between neighbouring columns (axis 'x') or rows ('y') to the nearest gap in the words.

    The shift is limited to ``max_shift`` of the smaller neighbour's size, so a column is never collapsed.
    """
    label = "table column" if axis == "x" else "table row"
    items = sorted(
        (e for e in els if e.label == label), key=lambda e: e.bbox.center[0 if axis == "x" else 1]
    )
    others = [e for e in els if e.label != label]
    if len(items) < 2 or not words:
        return els
    size = int(max(w.bbox.x1 if axis == "x" else w.bbox.y1 for w in words)) + 2
    prof = np.zeros(size + 1, dtype=int)
    for w in words:
        a, b = (w.bbox.x0, w.bbox.x1) if axis == "x" else (w.bbox.y0, w.bbox.y1)
        prof[max(0, int(a)) : max(0, int(b)) + 1] += 1
    boxes = [list(e.bbox.to_list()) for e in items]
    i0, i1 = (0, 2) if axis == "x" else (1, 3)
    for k in range(len(boxes) - 1):
        edge = (boxes[k][i1] + boxes[k + 1][i0]) / 2
        span = min(boxes[k][i1] - boxes[k][i0], boxes[k + 1][i1] - boxes[k + 1][i0])
        c = _valley(prof, int(edge), int(max_shift * span))
        if c is not None:
            boxes[k][i1] = boxes[k + 1][i0] = float(c)
    return others + [replace(e, bbox=BBox(*b)) for e, b in zip(items, boxes, strict=True)]


def build(s: dict, els, min_span_cover: float = 0.5):
    t = build_grid(els, s["table_box"], 0, 1.0, min_span_cover=min_span_cover)
    assign_words(t, s["words"], min_confidence=0.0)
    return t


def fast_score(pt, gt) -> dict:
    p, g = RB.cells_of(pt), RB.cells_of(gt)
    sp, sg = (pt.n_rows, pt.n_cols), (gt.n_rows, gt.n_cols)
    return {
        "teds": M.teds(p, pt.n_rows, g, gt.n_rows) if p else 0.0, "cell_acc": M.cell_accuracy(p, g) if p else 0.0,
        "exact": float(M.exact_table_match(p, sp, g, sg)) if p else 0.0, "shape_ok": float(sp == sg),
        "header_rows_ok": float(pt.header_rows == gt.header_rows),
    }  # fmt: skip


def paired_bootstrap(delta: np.ndarray, n: int = 4000, seed: int = 1) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)])
    return float(delta.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    manifest = json.loads((RB.DATA / "manifest.json").read_text(encoding="utf-8"))
    ids = manifest["ids"][: a.limit] if a.limit else manifest["ids"]
    samples = {i: RB.load_sample(i) for i in ids}
    gts = {i: RB.gt_table(samples[i]) for i in ids}
    styles = {i: RB.ruling_style(Image.open(samples[i]["image_path"])) for i in ids}
    order = sorted(ids)
    random.Random(a.seed).shuffle(order)  # noqa: S311
    half_a, half_b = set(order[: len(order) // 2]), set(order[len(order) // 2 :])

    preds = {
        name: predict(ids, mid, rev, name.split()[0], log) for name, (mid, rev) in MODELS.items()
    }
    base_els = preds["v1.1-all (baseline)"]

    def evaluate(make) -> dict[str, dict]:
        return {i: fast_score(make(i), gts[i]) for i in ids}

    results: dict[str, dict] = {}
    t0 = time.perf_counter()

    def record(name: str, per: dict, family: str, note: str = "") -> None:
        results[name] = {"family": family, "note": note, "per": per}
        log(
            f"  {name}: TEDS {np.mean([per[i]['teds'] for i in ids]):.4f}  ({time.perf_counter() - t0:.0f}s)"
        )

    be = base_els
    record("baseline", evaluate(lambda i: build(samples[i], filt(be[i]))), "baseline")
    for t in (0.3, 0.4, 0.5, 0.7, 0.8):
        record(
            f"threshold {t}",
            evaluate(lambda i, t=t: build(samples[i], filt(be[i], t, t, t, t, t))),
            "global threshold",
        )
    grid = list(itertools.product((0.3, 0.6, 0.8), (0.3, 0.6, 0.8)))  # (columns, spanning cells)
    for tc, ts in grid:
        if (tc, ts) != (0.6, 0.6):
            record(
                f"per-class cols {tc} / spans {ts}",
                evaluate(lambda i, tc=tc, ts=ts: build(samples[i], filt(be[i], tc=tc, ts=ts))),
                "per-class threshold",
            )
    for c in (0.3, 0.7):
        record(
            f"span cover {c}",
            evaluate(lambda i, c=c: build(samples[i], filt(be[i]), c)),
            "span assignment",
        )
    record(
        "snap columns to word gaps",
        evaluate(lambda i: build(samples[i], snap(filt(be[i]), samples[i]["words"], "x"))),
        "word-aware post-processing",
    )
    record(
        "snap rows to word gaps",
        evaluate(lambda i: build(samples[i], snap(filt(be[i]), samples[i]["words"], "y"))),
        "word-aware post-processing",
    )
    record(
        "snap columns and rows",
        evaluate(
            lambda i: build(
                samples[i],
                snap(snap(filt(be[i]), samples[i]["words"], "x"), samples[i]["words"], "y"),
            )
        ),
        "word-aware post-processing",
    )
    for name in ("v1.1-pub", "v1.0"):
        pe = preds[name]
        record(
            f"model {name}",
            evaluate(lambda i, pe=pe: build(samples[i], filt(pe[i]))),
            "alternative model",
            MODELS[name][0],
        )

    # ---- compare with the baseline, per slice, on half A (selection) and half B (held-out)
    def delta(name: str, key: str, subset: set[str]) -> np.ndarray:
        return np.array(
            [
                results[name]["per"][i][key] - results["baseline"]["per"][i][key]
                for i in sorted(subset)
            ]
        )

    summary = []
    slice_sets = {"all": set(ids), "no rules": {i for i in ids if styles[i] == "no rules"},
                  "horizontal rules": {i for i in ids if styles[i] == "horizontal rules"},
                  "with merged cells": {i for i in ids if any(c.row_span > 1 or c.col_span > 1 for c in gts[i].cells)},
                  "multi-level header": {i for i in ids if gts[i].header_rows >= 2}}  # fmt: skip
    for name, r in results.items():
        row = {"variant": name, "family": r["family"], "note": r["note"]}
        for half, hs in (("A", half_a), ("B", half_b)):
            for sl, ss in slice_sets.items():
                sub = ss & hs
                if not sub:
                    continue
                m, lo, hi = (
                    paired_bootstrap(delta(name, "teds", sub))
                    if name != "baseline"
                    else (0.0, 0.0, 0.0)
                )
                row[f"{half}:{sl}"] = {
                    "n": len(sub), "teds": float(np.mean([r["per"][i]["teds"] for i in sub])),
                    "delta_teds": m, "ci95": [lo, hi],
                    "cell_acc": float(np.mean([r["per"][i]["cell_acc"] for i in sub])),
                    "exact": float(np.mean([r["per"][i]["exact"] for i in sub])),
                    "shape_ok": float(np.mean([r["per"][i]["shape_ok"] for i in sub])),
                }  # fmt: skip
        summary.append(row)
    # selection rule: best TEDS on half A within a family; report it on B
    best_by_family = {}
    for fam in sorted({r["family"] for r in results.values()} - {"baseline"}):
        cands = [s for s in summary if s["family"] == fam]
        best_by_family[fam] = max(cands, key=lambda s: s["A:all"]["teds"])["variant"]
    out = {
        "baseline": "microsoft/table-transformer-structure-recognition-v1.1-all, threshold 0.6, build_grid defaults",
        "n_tables": len(ids), "seed": a.seed, "half_a": sorted(half_a), "half_b": sorted(half_b),
        "ruling_counts": {s: sum(1 for i in ids if styles[i] == s) for s in set(styles.values())},
        "selection_rule": "best mean TEDS on half A within each family; verdict from the paired-bootstrap 95% CI of the TEDS difference on half B",
        "best_by_family": best_by_family, "summary": summary,
        "per_table_baseline": {i: results["baseline"]["per"][i] for i in ids},
    }  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

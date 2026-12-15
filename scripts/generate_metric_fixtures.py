"""Generate reference-computed TEDS / GriTS fixtures for ml/tests/test_metrics_reference.py.

The expected values come from the *original* implementations, pinned to commits:

* GriTS: microsoft/table-transformer ``src/grits.py`` (MIT) @ 16d124f616109746b7785f03085100f1f6247575
* TEDS:  ibm-aur-nlp/PubTabNet ``src/metric.py`` (Apache-2.0 header) @ 8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5

The reference code is downloaded at run time and never committed. It needs ``apted``, ``lxml``,
``distance`` and ``tqdm``; PyMuPDF's ``fitz.Rect`` (AGPL, not a project dependency) is replaced
by a tiny shim below that reproduces the Rect operations the reference uses.

Usage:  python scripts/generate_metric_fixtures.py [--grits-ref FILE] [--teds-ref FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np

GRITS_URL = "https://raw.githubusercontent.com/microsoft/table-transformer/16d124f616109746b7785f03085100f1f6247575/src/grits.py"
TEDS_URL = "https://raw.githubusercontent.com/ibm-aur-nlp/PubTabNet/8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5/src/metric.py"
OUT = Path(__file__).resolve().parents[1] / "ml" / "tests" / "fixtures" / "metric_reference.json"


class Rect:
    """Minimal stand-in for ``fitz.Rect`` (intersect / include_rect / get_area)."""

    def __init__(self, *a):
        if len(a) == 1:
            a = tuple(a[0])
        self.x0, self.y0, self.x1, self.y1 = (float(v) for v in a) if a else (0.0, 0.0, 0.0, 0.0)

    def get_area(self):
        w, h = self.x1 - self.x0, self.y1 - self.y0
        return w * h if w > 0 and h > 0 else 0.0

    def intersect(self, other):
        o = Rect(other) if not isinstance(other, Rect) else other
        return Rect(max(self.x0, o.x0), max(self.y0, o.y0), min(self.x1, o.x1), min(self.y1, o.y1))

    def include_rect(self, other):
        o = Rect(other) if not isinstance(other, Rect) else other
        return Rect(min(self.x0, o.x0), min(self.y0, o.y0), max(self.x1, o.x1), max(self.y1, o.y1))


SHA256 = {  # of the reference files at the pinned commits; the code is executed only if it matches
    "ref_grits": "75c13031657252c251f5d0b483aca2601e229a06d46e60d0aa3c739418f543d7",
    "ref_teds": "a9aedd313678b42e55b06c4b0a365d658ef495aaf3abb7fd6012a6e9f334f9f9",
}


def _load(url: str, local: str | None, name: str):
    if local:
        raw = Path(local).read_bytes()
    else:
        if not url.startswith("https://raw.githubusercontent.com/"):
            raise ValueError(f"refusing to download from {url}")
        raw = urllib.request.urlopen(url).read()  # noqa: S310  # nosec B310 - fixed https URL, hash-checked below
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256[name]:
        raise RuntimeError(f"{name}: unexpected SHA-256 {digest}; refusing to execute it")
    mod = types.ModuleType(name)
    # Hash-verified reference code from pinned commits; this script is a dev-only tool.
    exec(compile(raw.decode("utf-8"), name, "exec"), mod.__dict__)  # noqa: S102  # nosec B102
    return mod


def cell(r, c, text, rs=1, cs=1, w=60, h=20):
    return {"row": r, "col": c, "row_span": rs, "col_span": cs, "text": text,
            "bbox": [c * w, r * h, (c + cs) * w, (r + rs) * h]}  # fmt: skip


def random_table(rng: random.Random, n_rows: int, n_cols: int, merge_p: float = 0.25):
    taken = [[False] * n_cols for _ in range(n_rows)]
    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            if taken[r][c]:
                continue
            rs = cs = 1
            if rng.random() < merge_p:
                cs = rng.randint(1, min(3, n_cols - c))
                rs = rng.randint(1, min(2, n_rows - r))
                if any(taken[r + i][c + j] for i in range(rs) for j in range(cs)):
                    rs = cs = 1
            for i in range(rs):
                for j in range(cs):
                    taken[r + i][c + j] = True
            text = rng.choice(
                [
                    "",
                    "Total",
                    "12.5",
                    "Wrocław",
                    "Revenue 2021",
                    "n/a",
                    "A B",
                    str(rng.randint(0, 999)),
                ]
            )
            cells.append(cell(r, c, text, rs, cs))
    return cells, (n_rows, n_cols)  # fmt: skip


def mutate(rng, cells, shape, kind):
    cells = [dict(c) for c in cells]
    n_rows, n_cols = shape
    if kind == "text":
        for c in rng.sample(cells, max(1, len(cells) // 3)):
            c["text"] = c["text"][:-1] + "x" if c["text"] else "q"
    elif kind == "drop_cell":
        # blank one cell (the reference implementation crashes on grids with uncovered positions)
        c = cells[rng.randrange(len(cells))]
        cells[cells.index(c)] = cell(c["row"], c["col"], "", c["row_span"], c["col_span"])
    elif kind == "shift_bbox":
        for c in cells:
            c["bbox"] = [c["bbox"][0] + 7, c["bbox"][1] + 3, c["bbox"][2] + 7, c["bbox"][3] + 3]
    elif kind == "extra_row":
        cells += [cell(n_rows, j, "zz") for j in range(n_cols)]
        shape = (n_rows + 1, n_cols)
    elif kind == "split_spans":
        out = []
        for c in cells:
            for i in range(c["row_span"]):
                for j in range(c["col_span"]):
                    out.append(cell(c["row"] + i, c["col"] + j, c["text"] if i == j == 0 else ""))
        cells = out
    return cells, shape


def to_html(cells, n_rows):
    rows = [[] for _ in range(n_rows)]
    for c in cells:
        rows[c["row"]].append(c)
    out = ["<html><body><table>"]
    for r in rows:
        out.append("<tr>")
        for c in sorted(r, key=lambda c: c["col"]):
            attrs = (f' colspan="{c["col_span"]}"' if c["col_span"] > 1 else "") + (
                f' rowspan="{c["row_span"]}"' if c["row_span"] > 1 else ""
            )
            t = c["text"].replace("&", "&amp;").replace("<", "&lt;")
            out.append(f"<td{attrs}>{t}</td>")
        out.append("</tr>")
    out.append("</table></body></html>")
    return "".join(out)


def to_ref_cells(cells):
    return [
        {
            "row_nums": list(range(c["row"], c["row"] + c["row_span"])),
            "column_nums": list(range(c["col"], c["col"] + c["col_span"])),
            "bbox": list(map(float, c["bbox"])),
            "cell_text": " ".join(c["text"].split()),
        }
        for c in cells
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grits-ref")
    ap.add_argument("--teds-ref")
    args = ap.parse_args()

    fitz = types.ModuleType("fitz")
    fitz.Rect = Rect
    sys.modules["fitz"] = fitz
    sys.modules["parallel"] = types.SimpleNamespace(parallel_process=None)  # type: ignore[assignment]
    G = _load(GRITS_URL, args.grits_ref, "ref_grits")
    T = _load(TEDS_URL, args.teds_ref, "ref_teds")
    teds_full, teds_struct = T.TEDS(), T.TEDS(structure_only=True)

    rng = random.Random(20260101)  # noqa: S311 - seeded fixtures, not security
    pairs = []
    base_cases = {
        "identical": ([cell(0, 0, "A"), cell(0, 1, "B"), cell(1, 0, "1"), cell(1, 1, "2")], (2, 2)),
        "merged_header": ([cell(0, 0, "Head", cs=2), cell(1, 0, "1"), cell(1, 1, "2")], (2, 2)),
        "row_span": ([cell(0, 0, "R", rs=2), cell(0, 1, "x"), cell(1, 1, "y")], (2, 2)),
        "single_cell": ([cell(0, 0, "only")], (1, 1)),
    }
    for name, (cells, shape) in base_cases.items():
        pairs.append((name, cells, shape, cells, shape))
    pairs.append(("merge_vs_plain", base_cases["merged_header"][0], (2, 2),
                  [cell(0, 0, "Head"), cell(0, 1, ""), cell(1, 0, "1"), cell(1, 1, "2")], (2, 2)))  # fmt: skip
    for k in range(24):
        n_rows, n_cols = rng.randint(2, 6), rng.randint(2, 5)
        cells, shape = random_table(rng, n_rows, n_cols)
        kind = ["text", "drop_cell", "shift_bbox", "extra_row", "split_spans"][k % 5]
        pcells, pshape = mutate(rng, cells, shape, kind)
        pairs.append((f"random_{k:02d}_{kind}", pcells, pshape, cells, shape))

    cases = []
    for name, pc, ps, gc, gs in pairs:
        pred_html, gt_html = to_html(pc, ps[0]), to_html(gc, gs[0])
        rg, rp = to_ref_cells(gc), to_ref_cells(pc)
        top = G.grits_top(
            np.array(G.cells_to_relspan_grid(rg)), np.array(G.cells_to_relspan_grid(rp))
        )
        con = G.grits_con(
            np.array(G.cells_to_grid(rg, "cell_text"), dtype=object),
            np.array(G.cells_to_grid(rp, "cell_text"), dtype=object),
        )
        loc = G.grits_loc(
            np.array(G.cells_to_grid(rg, "bbox")), np.array(G.cells_to_grid(rp, "bbox"))
        )
        cases.append({
            "name": name, "pred": pc, "pred_shape": list(ps), "gt": gc, "gt_shape": list(gs),
            "teds": teds_full.evaluate(pred_html, gt_html),
            "teds_struct": teds_struct.evaluate(pred_html, gt_html),
            "grits_top": top[0], "grits_con": con[0], "grits_loc": loc[0],
        })  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "references": {"grits": GRITS_URL, "teds": TEDS_URL},
        "seed": 20260101,
        "cases": cases,
    }, indent=1), encoding="utf-8")  # fmt: skip
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()

"""Evaluation metrics, each tested against hand-computed values (see ml/tests/test_metrics.py).

Detection:  precision / recall / F1 at an IoU threshold, mean IoU, COCO-style AP / mAP.
Structure:  TEDS (tree edit distance on the HTML-like table tree), GriTS (Top / Con / Loc),
            cell-level accuracy, exact-table accuracy.
OCR:        character error rate (CER), word error rate (WER).

GriTS and TEDS are re-implementations following the original papers (Smock et al., 2023;
Zhong et al., 2020). They can differ slightly from the reference code, so numbers computed here
should be compared with each other, not blindly with published figures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ml.geometry import BBox

# ------------------------------------------------------------------------ edit distance ----


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate = edit distance / len(reference). Reference must be non-empty."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def norm_text(s: str) -> str:
    return "".join(s.split())


def text_similarity(a: str, b: str) -> float:
    """1 - normalised edit distance, in [0, 1]; two empty strings are identical."""
    a, b = norm_text(a), norm_text(b)
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


# ------------------------------------------------------------------------ detection --------


@dataclass(slots=True)
class DetectionScores:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    mean_iou: float


def match_detections(
    preds: list[tuple[BBox, float]], gts: list[BBox], iou_thr: float
) -> list[tuple[int, int | None, float]]:
    """Greedy matching by descending score. Returns (pred_idx, gt_idx or None, iou)."""
    order = sorted(range(len(preds)), key=lambda i: preds[i][1], reverse=True)
    used: set[int] = set()
    out = []
    for i in order:
        best, best_iou = None, 0.0
        for j, g in enumerate(gts):
            if j in used:
                continue
            iou = preds[i][0].iou(g)
            if iou >= iou_thr and iou > best_iou:
                best, best_iou = j, iou
        if best is not None:
            used.add(best)
        out.append((i, best, best_iou))
    return out


def detection_scores(
    per_image: list[tuple[list[tuple[BBox, float]], list[BBox]]], iou_thr: float = 0.5
) -> DetectionScores:
    tp = fp = fn = 0
    ious: list[float] = []
    for preds, gts in per_image:
        m = match_detections(preds, gts, iou_thr)
        matched = [x for x in m if x[1] is not None]
        tp += len(matched)
        fp += len(m) - len(matched)
        fn += len(gts) - len(matched)
        ious += [x[2] for x in matched]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return DetectionScores(p, r, 2 * p * r / (p + r) if p + r else 0.0, tp, fp, fn,
                           float(np.mean(ious)) if ious else 0.0)  # fmt: skip


def average_precision(
    per_image: list[tuple[list[tuple[BBox, float]], list[BBox]]], iou_thr: float
) -> float:
    """All-point interpolated AP (area under the monotone precision envelope)."""
    records: list[tuple[float, bool]] = []
    n_gt = 0
    for preds, gts in per_image:
        n_gt += len(gts)
        for i, j, _ in match_detections(preds, gts, iou_thr):
            records.append((preds[i][1], j is not None))
    if n_gt == 0:
        return 0.0
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records], dtype=float)
    fp = np.cumsum([not r[1] for r in records], dtype=float)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def mean_ap(per_image, thresholds: Sequence[float] = tuple(np.arange(0.5, 0.96, 0.05))) -> float:
    """COCO-style mAP@[.5:.95] for a single class."""
    return float(np.mean([average_precision(per_image, t) for t in thresholds]))


# ------------------------------------------------------------------------ TEDS -------------


@dataclass(slots=True)
class _Node:
    tag: str
    attrs: tuple = ()
    text: str = ""
    children: list[_Node] | None = None

    def size(self) -> int:
        return 1 + sum(c.size() for c in (self.children or []))


def table_tree(cells: list[dict], n_rows: int) -> _Node:
    """cells: dicts with row, col, row_span, col_span, text. Build table > tr > td tree."""
    rows: list[list[dict]] = [[] for _ in range(n_rows)]
    for c in cells:
        rows[c["row"]].append(c)
    trs = [
        _Node("tr", children=[
            _Node("td", (c["row_span"], c["col_span"]), norm_text(c["text"])) for c in sorted(r, key=lambda c: c["col"])
        ])
        for r in rows
    ]  # fmt: skip
    return _Node("table", children=trs)


def _rename_cost(a: _Node, b: _Node) -> float:
    if a.tag != b.tag:
        return 1.0
    if a.tag == "td":
        if a.attrs != b.attrs:
            return 1.0
        return 1.0 - text_similarity(a.text, b.text) if (a.text or b.text) else 0.0
    return 0.0


def _tree_edit_distance(t1: _Node, t2: _Node) -> float:
    """Zhang-Shasha ordered tree edit distance with unit insert/delete and custom rename cost."""

    def prep(root: _Node):
        nodes: list[_Node] = []
        lmd: list[int] = []

        def post(n: _Node) -> int:
            first = -1
            for c in n.children or []:
                li = post(c)
                if first < 0:
                    first = li
            nodes.append(n)
            idx = len(nodes) - 1
            lmd.append(first if first >= 0 else idx)
            return lmd[idx]

        post(root)
        keyroots = sorted({max(i for i in range(len(nodes)) if lmd[i] == v) for v in set(lmd)})
        return nodes, lmd, keyroots

    n1, l1, k1 = prep(t1)
    n2, l2, k2 = prep(t2)
    td = np.zeros((len(n1), len(n2)))
    for i in k1:
        for j in k2:
            m, n = i - l1[i] + 2, j - l2[j] + 2
            fd = np.zeros((m, n))
            fd[1:, 0] = np.arange(1, m)
            fd[0, 1:] = np.arange(1, n)
            for x in range(1, m):
                for y in range(1, n):
                    ii, jj = l1[i] + x - 1, l2[j] + y - 1
                    if l1[ii] == l1[i] and l2[jj] == l2[j]:
                        fd[x, y] = min(
                            fd[x - 1, y] + 1,
                            fd[x, y - 1] + 1,
                            fd[x - 1, y - 1] + _rename_cost(n1[ii], n2[jj]),
                        )
                        td[ii, jj] = fd[x, y]
                    else:
                        p, q = l1[ii] - l1[i], l2[jj] - l2[j]
                        fd[x, y] = min(fd[x - 1, y] + 1, fd[x, y - 1] + 1, fd[p, q] + td[ii, jj])
    return float(td[-1, -1])


def teds(pred_cells: list[dict], pred_rows: int, gt_cells: list[dict], gt_rows: int) -> float:
    """TEDS = 1 - TED / max(|T_pred|, |T_gt|). 1.0 means identical structure and content."""
    if not pred_cells and not gt_cells:
        return 1.0
    a, b = table_tree(pred_cells, pred_rows), table_tree(gt_cells, gt_rows)
    return 1.0 - _tree_edit_distance(a, b) / max(a.size(), b.size())


# ------------------------------------------------------------------------ GriTS ------------


def _align_1d(sim: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """Order-preserving alignment maximising total similarity; gaps score 0 (Needleman-Wunsch)."""
    m, n = sim.shape
    dp = np.zeros((m + 1, n + 1))
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + sim[i - 1, j - 1])
    pairs, i, j = [], m, n
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j]:
            i -= 1
        elif dp[i, j] == dp[i, j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return float(dp[m, n]), pairs[::-1]


def grits(
    pred: list[list], gt: list[list], sim: Callable[[object, object], float], iters: int = 4
) -> tuple[float, float, float]:
    """GriTS on two matrices of arbitrary cell objects. Returns (precision, recall, f1).

    The 2-D most-similar-subtable problem is solved by alternating exact 1-D alignments of rows
    (columns fixed) and columns (rows fixed), as in the factored heuristic of the original paper.
    """
    if not pred or not gt or not pred[0] or not gt[0]:
        return (
            (1.0, 1.0, 1.0)
            if (not pred or not pred[0]) and (not gt or not gt[0])
            else (0.0, 0.0, 0.0)
        )
    m, n, p, q = len(pred), len(pred[0]), len(gt), len(gt[0])
    cell = np.array(
        [
            [[[sim(pred[i][j], gt[k][c]) for c in range(q)] for k in range(p)] for j in range(n)]
            for i in range(m)
        ]
    )
    col_pairs = [(j, j) for j in range(min(n, q))]
    best = 0.0
    for _ in range(iters):
        row_sim = np.zeros((m, p))
        for j, c in col_pairs:
            row_sim += cell[:, j, :, c]
        _, row_pairs = _align_1d(row_sim)
        col_sim = np.zeros((n, q))
        for i, k in row_pairs:
            col_sim += cell[i, :, k, :]
        total, col_pairs_new = _align_1d(col_sim)
        if total <= best + 1e-12 and col_pairs_new == col_pairs:
            best = max(best, total)
            break
        best, col_pairs = max(best, total), col_pairs_new
    prec, rec = best / (m * n), best / (p * q)
    return prec, rec, (2 * best / (m * n + p * q))


def _dense(
    cells: list[dict], n_rows: int, n_cols: int, field: Callable[[dict], object]
) -> list[list]:
    """Dense grid where every covered position holds the anchor cell's attribute (GriTS convention)."""
    g: list[list] = [[None] * n_cols for _ in range(n_rows)]
    for c in cells:
        for r in range(c["row"], min(c["row"] + c["row_span"], n_rows)):
            for k in range(c["col"], min(c["col"] + c["col_span"], n_cols)):
                g[r][k] = field(c)
    return g


def grits_top(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Topology: each position holds (row_span, col_span, offset inside the span)."""

    def topo(cells, shape):
        g: list[list] = [[None] * shape[1] for _ in range(shape[0])]
        for c in cells:
            for r in range(c["row"], min(c["row"] + c["row_span"], shape[0])):
                for k in range(c["col"], min(c["col"] + c["col_span"], shape[1])):
                    g[r][k] = (c["row_span"], c["col_span"], r - c["row"], k - c["col"])
        return g

    return grits(
        topo(pred_cells, pred_shape), topo(gt_cells, gt_shape), lambda a, b: float(a == b)
    )[2]


def grits_con(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Content: text similarity (normalised edit distance) at aligned positions."""
    a = _dense(pred_cells, pred_shape[0], pred_shape[1], lambda c: c["text"])
    b = _dense(gt_cells, gt_shape[0], gt_shape[1], lambda c: c["text"])
    return grits(a, b, lambda x, y: text_similarity(str(x or ""), str(y or "")))[2]


def grits_loc(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Location: IoU of cell bounding boxes at aligned positions."""
    a = _dense(pred_cells, pred_shape[0], pred_shape[1], lambda c: c["bbox"])
    b = _dense(gt_cells, gt_shape[0], gt_shape[1], lambda c: c["bbox"])

    def iou(x, y):
        return 0.0 if x is None or y is None else BBox.from_any(x).iou(BBox.from_any(y))

    return grits(a, b, iou)[2]


# ------------------------------------------------------------------------ cell-level -------


def cell_accuracy(pred_cells: list[dict], gt_cells: list[dict], require_span: bool = True) -> float:
    """Fraction of ground-truth cells reproduced: same position (and span) and identical text."""
    if not gt_cells:
        return 1.0
    pred = {(c["row"], c["col"]): c for c in pred_cells}
    ok = 0
    for g in gt_cells:
        p = pred.get((g["row"], g["col"]))
        if p is None or norm_text(p["text"]) != norm_text(g["text"]):
            continue
        if require_span and (p["row_span"], p["col_span"]) != (g["row_span"], g["col_span"]):
            continue
        ok += 1
    return ok / len(gt_cells)


def exact_table_match(pred_cells, pred_shape, gt_cells, gt_shape) -> bool:
    return (
        pred_shape == gt_shape
        and len(pred_cells) == len(gt_cells)
        and cell_accuracy(pred_cells, gt_cells) == 1.0
    )

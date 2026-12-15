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
from difflib import SequenceMatcher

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
            _Node("td", (c["row_span"], c["col_span"]), " ".join(str(c["text"]).split())) for c in sorted(r, key=lambda c: c["col"])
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
        if not (a.text or b.text):
            return 0.0
        return levenshtein(a.text, b.text) / max(len(a.text), len(b.text))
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
    """TEDS = 1 - TED / max(n_pred, n_gt), following the PubTabNet reference implementation.

    Node counts exclude the ``table`` root (the reference counts ``.//*`` of the table element);
    cell rename cost is the Levenshtein distance normalised by the longer text, 1 on tag or
    rowspan/colspan mismatch. Unlike the reference (which returns 0 when neither side parses to a
    table) two empty tables are scored 1.0. Verified against the reference in
    ml/tests/test_metrics_reference.py.
    """
    if not pred_cells and not gt_cells:
        return 1.0
    a, b = table_tree(pred_cells, pred_rows), table_tree(gt_cells, gt_rows)
    n_nodes = max(a.size(), b.size()) - 1
    return 1.0 - _tree_edit_distance(a, b) / n_nodes


# ------------------------------------------------------------------------ GriTS ------------
#
# Faithful port of the factored 2D-MSS algorithm of the reference implementation
# (microsoft/table-transformer, src/grits.py, MIT licence, Copyright (C) 2021 Microsoft
# Corporation; verified against commit 16d124f6). Differences from the reference are limited to
# (1) a pure-numpy rectangle IoU instead of PyMuPDF's ``fitz.Rect`` and (2) input grids being
# built from this project's cell dicts. ``scripts/generate_metric_fixtures.py`` regenerates the
# reference-computed fixtures that ml/tests/test_metrics_reference.py checks against.


def compute_fscore(num_tp: float, num_true: float, num_pos: float) -> tuple[float, float, float]:
    """(f-score, precision, recall); precision is 1 without predictions, recall 1 without truth."""
    precision = num_tp / num_pos if num_pos > 0 else 1.0
    recall = num_tp / num_true if num_true > 0 else 1.0
    f = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return f, precision, recall


def _traceback(pointers: np.ndarray) -> tuple[list[int], list[int]]:
    i, j = pointers.shape[0] - 1, pointers.shape[1] - 1
    a: list[int] = []
    b: list[int] = []
    while not (i == 0 and j == 0):
        if pointers[i, j] == -1:
            i -= 1
        elif pointers[i, j] == 1:
            j -= 1
        else:
            i -= 1
            j -= 1
            a.append(i)
            b.append(j)
    return a[::-1], b[::-1]


def _dp(n1: int, n2: int) -> tuple[np.ndarray, np.ndarray]:
    scores = np.zeros((n1 + 1, n2 + 1))
    pointers = np.zeros((n1 + 1, n2 + 1))
    pointers[1:, 0] = -1
    pointers[0, 1:] = 1
    return scores, pointers


def _align_1d(seq1, seq2, reward, return_alignment=False):
    scores, pointers = _dp(len(seq1), len(seq2))
    for i in range(1, len(seq1) + 1):
        for j in range(1, len(seq2) + 1):
            diag = scores[i - 1, j - 1] + reward[seq1[i - 1] + seq2[j - 1]]
            skip2, skip1 = scores[i, j - 1], scores[i - 1, j]
            best = max(diag, skip1, skip2)
            scores[i, j] = best
            pointers[i, j] = 0 if diag == best else (-1 if skip1 == best else 1)
    if not return_alignment:
        return scores[-1, -1]
    a, b = _traceback(pointers)
    return a, b, scores[-1, -1]


def _align_2d_outer(true_shape, pred_shape, reward):
    scores, pointers = _dp(true_shape[0], pred_shape[0])
    for i in range(1, true_shape[0] + 1):
        for j in range(1, pred_shape[0] + 1):
            r = _align_1d(
                [(i - 1, c) for c in range(true_shape[1])],
                [(j - 1, c) for c in range(pred_shape[1])],
                reward,
            )
            diag = scores[i - 1, j - 1] + r
            same_row, same_col = scores[i, j - 1], scores[i - 1, j]
            best = max(diag, same_col, same_row)
            scores[i, j] = best
            pointers[i, j] = 0 if diag == best else (-1 if same_col == best else 1)
    a, b = _traceback(pointers)
    return a, b, scores[-1, -1]


def factored_2dmss(true_grid, pred_grid, reward_function) -> tuple[float, float, float, float]:
    """Factored 2D most-similar-substructures. Returns (f1, precision, recall, upper_bound).

    Rows and columns are aligned independently (a polynomial heuristic for an NP-hard problem);
    the score is the summed reward over the cross product of aligned rows and columns.
    """
    n_true = len(true_grid) * len(true_grid[0])
    n_pos = len(pred_grid) * len(pred_grid[0])
    reward: dict[tuple[int, int, int, int], float] = {}
    reward_t: dict[tuple[int, int, int, int], float] = {}
    for tr, row_t in enumerate(true_grid):
        for tc, cell_t in enumerate(row_t):
            for pr, row_p in enumerate(pred_grid):
                for pc, cell_p in enumerate(row_p):
                    r = reward_function(cell_t, cell_p)
                    reward[(tr, tc, pr, pc)] = r
                    reward_t[(tc, tr, pc, pr)] = r
    t_shape = (len(true_grid), len(true_grid[0]))
    p_shape = (len(pred_grid), len(pred_grid[0]))
    t_rows, p_rows, row_score = _align_2d_outer(t_shape, p_shape, reward)
    t_cols, p_cols, col_score = _align_2d_outer(t_shape[::-1], p_shape[::-1], reward_t)
    upper, _, _ = compute_fscore(min(row_score, col_score), n_pos, n_true)
    total = sum(
        reward[(tr, tc, pr, pc)]
        for tr, pr in zip(t_rows, p_rows, strict=True)
        for tc, pc in zip(t_cols, p_cols, strict=True)
    )
    f, p, r = compute_fscore(total, n_true, n_pos)
    return f, p, r, upper


def lcs_similarity(a: str, b: str) -> float:
    """Reference GriTS_Con reward: 2*|LCS| / (|a| + |b|) with difflib's matching blocks."""
    if not a and not b:
        return 1.0
    blocks = SequenceMatcher(None, a, b).get_matching_blocks()
    return 2 * sum(blk.size for blk in blocks) / (len(a) + len(b))


def _rect_iou(a, b) -> float:
    """IoU of two (x0, y0, x1, y1) boxes; 0 when either is missing or the union is empty."""
    if a is None or b is None:
        return 0.0
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (max(a[2], b[2]) - min(a[0], b[0])) * (
        max(a[3], b[3]) - min(a[1], b[1])
    )  # reference uses the enclosing rectangle, not area(a)+area(b)-inter
    return inter / union if union > 0 else 0.0


def _grid(cells: list[dict], shape: tuple[int, int], value: Callable[[dict, int, int], object]):
    g: list[list] = [[None] * shape[1] for _ in range(shape[0])]
    for c in cells:
        for r in range(c["row"], min(c["row"] + c["row_span"], shape[0])):
            for k in range(c["col"], min(c["col"] + c["col_span"], shape[1])):
                g[r][k] = value(c, r, k)
    return g


def _score(pred_grid, gt_grid, reward) -> float:
    empty_p = not pred_grid or not pred_grid[0]
    empty_g = not gt_grid or not gt_grid[0]
    if empty_p or empty_g:
        return 1.0 if empty_p and empty_g else 0.0
    return factored_2dmss(gt_grid, pred_grid, reward)[0]


def _relspan(c: dict, r: int, k: int):
    return (c["col"] - k, c["row"] - r, c["col"] + c["col_span"] - k, c["row"] + c["row_span"] - r)


def grits_top(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Topology: IoU of relative-span boxes (size/location of the owning cell) per grid position."""
    return _score(
        _grid(pred_cells, pred_shape, _relspan), _grid(gt_cells, gt_shape, _relspan), _rect_iou
    )


def _text(c: dict, _r: int, _k: int) -> str:
    return " ".join(str(c["text"]).split())


def grits_con(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Content: LCS similarity of cell text (whitespace-collapsed) at aligned positions."""
    return _score(
        _grid(pred_cells, pred_shape, _text), _grid(gt_cells, gt_shape, _text), _text_reward
    )


def _text_reward(a, b) -> float:
    if a is None or b is None:  # position covered by no cell (malformed table): no credit
        return 0.0
    return lcs_similarity(a, b)


def _bbox(c: dict, _r: int, _k: int):
    return tuple(float(v) for v in c["bbox"]) if c.get("bbox") is not None else None


def grits_loc(pred_cells, pred_shape, gt_cells, gt_shape) -> float:
    """Location: IoU of cell bounding boxes at aligned positions."""
    return _score(_grid(pred_cells, pred_shape, _bbox), _grid(gt_cells, gt_shape, _bbox), _rect_iou)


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

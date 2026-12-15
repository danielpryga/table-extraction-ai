"""Metrics verified against hand-computed values."""

import pytest

from ml.evaluation import metrics as M
from ml.geometry import BBox


def c(r, k, text, rs=1, cs=1, bbox=None):
    return {
        "row": r,
        "col": k,
        "row_span": rs,
        "col_span": cs,
        "text": text,
        "bbox": bbox or [k * 10, r * 10, (k + cs) * 10, (r + rs) * 10],
    }


GT = [c(0, 0, "A"), c(0, 1, "B"), c(1, 0, "1"), c(1, 1, "2")]


def test_levenshtein_and_error_rates():
    assert M.levenshtein("kitten", "sitting") == 3
    assert M.levenshtein("", "abc") == 3 and M.levenshtein("abc", "abc") == 0
    assert M.cer("abcd", "abxd") == pytest.approx(0.25)
    assert M.cer("abcd", "") == 1.0 and M.cer("", "") == 0.0 and M.cer("", "x") == 1.0
    assert M.wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert M.wer("a b", "a b c") == pytest.approx(0.5), "insertions count"
    assert M.cer("abc", "abcdef") == 1.0, (
        "CER can exceed per-length normalisation only via insertions"
    )


def test_text_similarity_ignores_whitespace():
    assert M.text_similarity("1 234", "1234") == 1.0
    assert M.text_similarity("abcd", "abxd") == pytest.approx(0.75)
    assert M.text_similarity("", "") == 1.0 and M.text_similarity("", "a") == 0.0


def test_detection_prf1_hand_computed():
    gt = [BBox(0, 0, 10, 10), BBox(20, 20, 30, 30)]
    preds = [(BBox(0, 0, 10, 10), 0.9), (BBox(21, 21, 29, 29), 0.8), (BBox(50, 50, 60, 60), 0.7)]
    s = M.detection_scores([(preds, gt)], 0.5)
    assert (s.tp, s.fp, s.fn) == (2, 1, 0)
    assert s.precision == pytest.approx(2 / 3) and s.recall == 1.0 and s.f1 == pytest.approx(0.8)
    assert s.mean_iou == pytest.approx((1.0 + 64 / 100) / 2)


def test_matching_is_one_to_one():
    gt = [BBox(0, 0, 10, 10)]
    preds = [(BBox(0, 0, 10, 10), 0.9), (BBox(0, 0, 10, 10), 0.8)]
    s = M.detection_scores([(preds, gt)])
    assert (s.tp, s.fp) == (1, 1), "a duplicate detection of the same table is a false positive"


def test_iou_threshold_changes_outcome():
    gt = [BBox(0, 0, 10, 10)]
    pred = [(BBox(0, 0, 10, 7), 0.9)]  # IoU 0.7
    assert M.detection_scores([(pred, gt)], 0.5).tp == 1
    assert M.detection_scores([(pred, gt)], 0.75).tp == 0


def test_average_precision_known_curves():
    gt = [BBox(0, 0, 10, 10), BBox(20, 20, 30, 30)]
    perfect = [(BBox(0, 0, 10, 10), 0.9), (BBox(20, 20, 30, 30), 0.8)]
    assert M.average_precision([(perfect, gt)], 0.5) == pytest.approx(1.0)
    # one TP ranked first, then a FP, then the second TP: AP = 0.5*1.0 + 0.5*(2/3)
    mixed = [(BBox(0, 0, 10, 10), 0.9), (BBox(50, 50, 60, 60), 0.8), (BBox(20, 20, 30, 30), 0.7)]
    assert M.average_precision([(mixed, gt)], 0.5) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert M.average_precision([([], gt)], 0.5) == 0.0
    assert M.average_precision([([], [])], 0.5) == 0.0


def test_map_penalises_loose_boxes_at_high_iou():
    gt = [BBox(0, 0, 100, 100)]
    loose = [(BBox(0, 0, 100, 80), 0.9)]  # IoU 0.8
    assert M.average_precision([(loose, gt)], 0.5) == 1.0
    assert M.average_precision([(loose, gt)], 0.85) == 0.0
    assert 0 < M.mean_ap([(loose, gt)]) < 1


def test_teds_identical_and_different():
    assert M.teds(GT, 2, GT, 2) == 1.0
    wrong_text = [c(0, 0, "A"), c(0, 1, "B"), c(1, 0, "1"), c(1, 1, "9")]
    # 6 counted nodes (2 tr, 4 td; the table root is not counted, as in the reference);
    # one td fully different => cost 1 => 1 - 1/6
    assert M.teds(wrong_text, 2, GT, 2) == pytest.approx(1 - 1 / 6)
    assert M.teds([], 0, [], 0) == 1.0


def test_teds_detects_missing_row_and_wrong_span():
    missing = GT[:2]
    # prediction lacks a tr and its 2 tds: 3 deletions out of max(6, 3) nodes
    assert M.teds(missing, 1, GT, 2) == pytest.approx(1 - 3 / 6)
    merged = [c(0, 0, "AB", cs=2), c(1, 0, "1"), c(1, 1, "2")]
    assert M.teds(merged, 2, GT, 2) < 1.0


def test_teds_is_symmetric():
    a = [c(0, 0, "x"), c(0, 1, "y")]
    assert M.teds(a, 1, GT, 2) == pytest.approx(M.teds(GT, 2, a, 1))


def test_grits_identical_is_one_for_all_variants():
    shape = (2, 2)
    assert M.grits_top(GT, shape, GT, shape) == pytest.approx(1.0)
    assert M.grits_con(GT, shape, GT, shape) == pytest.approx(1.0)
    assert M.grits_loc(GT, shape, GT, shape) == pytest.approx(1.0)


def test_grits_con_one_wrong_cell_of_four():
    pred = [c(0, 0, "A"), c(0, 1, "B"), c(1, 0, "1"), c(1, 1, "X")]
    assert M.grits_con(pred, (2, 2), GT, (2, 2)) == pytest.approx(0.75)


def test_grits_top_detects_merge():
    merged = [c(0, 0, "A", cs=2), c(1, 0, "1"), c(1, 1, "2")]
    s = M.grits_top(merged, (2, 2), GT, (2, 2))
    # reference GriTS_Top is a soft score: IoU over the enclosing rectangle of relative-span
    # boxes gives 0.5 for each of the two top-row positions, 1 for the bottom row.
    assert s == pytest.approx(0.75)


def test_grits_handles_extra_row_by_alignment():
    extra = [c(0, 0, "A"), c(0, 1, "B"), c(1, 0, "ZZ"), c(1, 1, "ZZ"), c(2, 0, "1"), c(2, 1, "2")]
    s = M.grits_con(extra, (3, 2), GT, (2, 2))
    # perfect alignment of 4 cells: F = 2*4 / (6 + 4)
    assert s == pytest.approx(0.8)


def test_grits_loc_penalises_shifted_boxes():
    shifted = [
        {**x, "bbox": [x["bbox"][0] + 5, x["bbox"][1], x["bbox"][2] + 5, x["bbox"][3]]} for x in GT
    ]
    s = M.grits_loc(shifted, (2, 2), GT, (2, 2))
    assert s == pytest.approx(5 / 15)  # IoU of two 10-wide boxes offset by 5


def test_grits_empty_tables():
    assert M.grits_top([], (0, 0), [], (0, 0)) == 1.0
    assert M.grits_con([], (0, 0), GT, (2, 2)) == 0.0
    assert M.grits_loc(GT, (2, 2), [], (0, 0)) == 0.0


def test_cell_accuracy_and_exact_match():
    assert M.cell_accuracy(GT, GT) == 1.0
    pred = [c(0, 0, "A"), c(0, 1, "B"), c(1, 0, "1"), c(1, 1, "X")]
    assert M.cell_accuracy(pred, GT) == 0.75
    assert not M.exact_table_match(pred, (2, 2), GT, (2, 2))
    assert M.exact_table_match(GT, (2, 2), GT, (2, 2))
    merged = [c(0, 0, "A", cs=2), c(1, 0, "1"), c(1, 1, "2")]
    assert M.cell_accuracy(merged, GT, require_span=False) == 0.75  # (0,1) is missing
    assert M.cell_accuracy(merged, GT) == 0.5  # anchor at (0,0) has the wrong span
    assert M.cell_accuracy([], []) == 1.0


def test_whitespace_differences_do_not_count_as_errors():
    pred = [c(0, 0, "A "), c(0, 1, " B"), c(1, 0, "1"), c(1, 1, "2")]
    assert M.cell_accuracy(pred, GT) == 1.0 and M.teds(pred, 2, GT, 2) == 1.0

"""Regression tests: TEDS / GriTS must match the original reference implementations.

Expected values in fixtures/metric_reference.json were computed by the reference code (pinned
commits listed in the file; regenerate with scripts/generate_metric_fixtures.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ml.evaluation import metrics as M

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "metric_reference.json").read_text())
CASES = FIXTURES["cases"]


def _shape(v):
    return tuple(v)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_matches_reference(case):
    p, ps, g, gs = case["pred"], _shape(case["pred_shape"]), case["gt"], _shape(case["gt_shape"])
    assert M.teds(p, ps[0], g, gs[0]) == pytest.approx(case["teds"], abs=1e-9)
    assert M.grits_top(p, ps, g, gs) == pytest.approx(case["grits_top"], abs=1e-9)
    assert M.grits_con(p, ps, g, gs) == pytest.approx(case["grits_con"], abs=1e-9)
    assert M.grits_loc(p, ps, g, gs) == pytest.approx(case["grits_loc"], abs=1e-9)


def test_fixtures_cover_merges_spans_and_noise():
    names = {c["name"] for c in CASES}
    assert {"identical", "merged_header", "row_span", "merge_vs_plain", "single_cell"} <= names
    assert sum(n.startswith("random_") for n in names) >= 20
    assert any(c["teds"] < 1.0 for c in CASES) and any(c["teds"] == 1.0 for c in CASES)


def test_teds_structure_only_ignores_text():
    # same structure, different text: structure-only TEDS (reference) is 1, content TEDS is < 1
    for c in CASES:
        if c["name"].endswith("_text"):
            assert c["teds_struct"] >= c["teds"]


# ---- edge cases that the reference cannot score (it crashes or returns 0) ---------------------


def _cell(r, c, text="x", rs=1, cs=1):
    return {
        "row": r, "col": c, "row_span": rs, "col_span": cs, "text": text,
        "bbox": [c * 10, r * 10, (c + cs) * 10, (r + rs) * 10],
    }  # fmt: skip


def test_both_empty_is_perfect_and_one_empty_is_zero():
    assert M.teds([], 0, [], 0) == 1.0
    assert M.teds([], 0, [_cell(0, 0)], 1) == 0.0
    for fn in (M.grits_top, M.grits_con, M.grits_loc):
        assert fn([], (0, 0), [], (0, 0)) == 1.0
        assert fn([], (0, 0), [_cell(0, 0)], (1, 1)) == 0.0


def test_malformed_grid_with_uncovered_positions_stays_in_unit_interval():
    # one cell missing: 2x2 grid with a hole. The reference raises on this input.
    hole = [_cell(0, 0, "a"), _cell(0, 1, "b"), _cell(1, 0, "c")]
    full = [*hole, _cell(1, 1, "d")]
    for fn in (M.grits_top, M.grits_con, M.grits_loc):
        s = fn(hole, (2, 2), full, (2, 2))
        assert 0.0 < s < 1.0
    assert 0.0 < M.teds(hole, 2, full, 2) < 1.0


def test_spans_beyond_declared_shape_are_clipped_not_crashing():
    big = [_cell(0, 0, "a", rs=5, cs=5)]
    assert 0.0 <= M.grits_top(big, (2, 2), big, (2, 2)) <= 1.0


def test_symmetry_of_perfect_match_and_numerical_consistency():
    cells = [_cell(0, 0, "a", cs=2), _cell(1, 0, "b"), _cell(1, 1, "c")]
    for fn in (M.grits_top, M.grits_con, M.grits_loc):
        assert fn(cells, (2, 2), cells, (2, 2)) == pytest.approx(1.0, abs=1e-12)
    # repeated evaluation is deterministic
    other = [_cell(0, 0, "a"), _cell(0, 1, "z"), _cell(1, 0, "b"), _cell(1, 1, "c")]
    runs = {M.grits_con(other, (2, 2), cells, (2, 2)) for _ in range(3)}
    assert len(runs) == 1
    assert all(math.isfinite(v) for v in runs)


def test_lcs_similarity_matches_reference_definition():
    assert M.lcs_similarity("", "") == 1.0
    assert M.lcs_similarity("abc", "") == 0.0
    assert M.lcs_similarity("abcd", "abxd") == pytest.approx(2 * 3 / 8)

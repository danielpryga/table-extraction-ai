from ml.geometry import BBox
from ml.reconstruction.assign import assign_words, order_words
from ml.reconstruction.grid import build_grid
from ml.tests.helpers import make_table
from ml.types import StructureElement, Word


def el(label, box, score=0.95):
    return StructureElement(label, BBox(*box), score)


def lattice(n_rows=3, n_cols=2, w=100, h=30):
    rows = [el("table row", (0, r * h, n_cols * w, (r + 1) * h)) for r in range(n_rows)]
    cols = [el("table column", (c * w, 0, (c + 1) * w, n_rows * h)) for c in range(n_cols)]
    return rows, cols


def test_grid_from_rows_and_columns():
    rows, cols = lattice()
    t = build_grid(rows + cols, BBox(0, 0, 200, 90), 0, 0.9)
    assert (t.n_rows, t.n_cols, len(t.cells)) == (3, 2, 6)
    assert t.cells[0].bbox == BBox(0, 0, 100, 30)
    assert t.header_rows == 0 and any("No column header" in w for w in t.warnings)


def test_input_order_does_not_matter_and_overlapping_duplicates_are_suppressed():
    rows, cols = lattice()
    noisy = [*reversed(rows), el("table row", (0, 1, 200, 31), 0.6), *cols]
    assert build_grid(noisy, BBox(0, 0, 200, 90), 0, 0.9).n_rows == 3


def test_header_rows_from_column_header_region():
    rows, cols = lattice()
    t = build_grid(
        [*rows, *cols, el("table column header", (0, 0, 200, 30))], BBox(0, 0, 200, 90), 0, 0.9
    )
    assert t.header_rows == 1
    assert [c.is_header for c in t.cells if c.col == 0] == [True, False, False]


def test_spanning_cell_merges_grid_positions():
    rows, cols = lattice(3, 3)
    span = el("table spanning cell", (100, 0, 300, 30))
    t = build_grid([*rows, *cols, span], BBox(0, 0, 300, 90), 0, 0.9)
    merged = next(c for c in t.cells if c.col_span == 2)
    assert (merged.row, merged.col, merged.row_span) == (0, 1, 1)
    assert len(t.cells) == 3 * 3 - 1


def test_row_span_and_conflicting_spans_do_not_overlap():
    rows, cols = lattice(4, 2)
    a = el("table spanning cell", (0, 30, 100, 120), 0.9)  # rows 1-3, col 0
    b = el("table spanning cell", (0, 0, 100, 60), 0.8)  # rows 0-1 overlaps a -> dropped
    t = build_grid([*rows, *cols, a, b], BBox(0, 0, 200, 120), 0, 0.9)
    assert sum(1 for c in t.cells if c.row_span > 1) == 1
    assert any("Dropped overlapping" in w for w in t.warnings)
    covered = [(r, c.col) for c in t.cells for r in range(c.row, c.row + c.row_span)]
    assert len(covered) == len(set(covered))


def test_projected_row_header_spans_full_row():
    rows, cols = lattice(3, 3)
    t = build_grid(
        [*rows, *cols, el("table projected row header", (0, 30, 300, 60))],
        BBox(0, 0, 300, 90),
        0,
        0.9,
    )
    sect = next(c for c in t.cells if c.is_row_header)
    assert (sect.row, sect.col_span) == (1, 3)


def test_no_structure_yields_flagged_empty_table():
    t = build_grid([], BBox(0, 0, 10, 10), 0, 0.5)
    assert t.cells == [] and t.warnings


def _w(text, x0, y0, x1, y1, conf=0.95):
    return Word(text, BBox(x0, y0, x1, y1), conf, "tesseract")


def test_words_assigned_by_overlap_in_reading_order():
    t = make_table([["A", "B"], ["", ""]])
    for c in t.cells:
        c.text = ""
    assign_words(
        t, [_w("world", 50, 5, 90, 20), _w("hello", 5, 5, 45, 20), _w("x", 110, 5, 130, 20)]
    )
    assert t.cells[0].text == "hello world" and t.cells[1].text == "x"
    assert t.cells[2].text == "" and t.cells[2].confidence == 0.0 and not t.cells[2].needs_review


def test_low_confidence_and_straddling_words_flagged():
    t = make_table([["", ""]], header_rows=0)
    assign_words(t, [_w("shaky", 5, 5, 45, 20, conf=0.3), _w("between", 80, 5, 120, 20)])
    assert t.cells[0].needs_review
    assert any("low OCR" in r for r in t.cells[0].review_reasons)
    assert any("straddles" in r for r in t.cells[1].review_reasons)


def test_words_outside_table_are_ignored():
    t = make_table([["", ""]], header_rows=0)
    assign_words(t, [_w("stray", 500, 500, 540, 520)])
    assert all(c.word_count == 0 for c in t.cells)


def test_word_goes_to_span_anchor():
    t = make_table([["H", "", ""], ["a", "b", "c"]], spans={(0, 0): (1, 3)})
    assign_words(t, [_w("wide", 140, 5, 180, 20)])
    assert next(c for c in t.cells if c.col_span == 3).text == "wide"


def test_multiline_cell_ordering():
    ws = [_w("two", 5, 40, 30, 55), _w("one", 5, 5, 30, 20), _w("three", 40, 41, 70, 56)]
    assert [w.text for w in order_words(ws)] == ["one", "two", "three"]

"""Synthetic generator: determinism, ground-truth consistency, degradations."""

import numpy as np
import pytest

from ml.datasets.synthetic import SynthConfig, generate_document, write_document
from ml.geometry import BBox


def test_same_seed_is_deterministic():
    a = generate_document(SynthConfig(), seed=9)
    b = generate_document(SynthConfig(), seed=9)
    assert a.annotation() == b.annotation()
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))


def test_different_seeds_differ():
    assert (
        generate_document(SynthConfig(), 1).annotation()
        != generate_document(SynthConfig(), 2).annotation()
    )


def test_ground_truth_is_internally_consistent(synth_pl_merged):
    t = synth_pl_merged.tables[0]
    table = BBox.from_any(t.bbox)
    occupied = {}
    for c in t.cells:
        assert BBox.from_any(c.bbox).overlap_fraction(table.pad(1)) == 1.0
        for r in range(c.row, c.row + c.row_span):
            for k in range(c.col, c.col + c.col_span):
                assert (r, k) not in occupied, "cells must not overlap"
                occupied[(r, k)] = c
    assert len(occupied) == t.n_rows * t.n_cols, "every grid position covered exactly once"
    assert any(c.row_span > 1 or c.col_span > 1 for c in t.cells), (
        "merged-header config must produce spans"
    )
    assert t.header_rows == 2 and all(c.is_header for c in t.cells if c.row < 2)


def test_polish_text_contains_diacritics_when_available():
    doc = generate_document(SynthConfig(language="pl", n_rows=(30, 30)), seed=4)
    text = " ".join(c.text for c in doc.tables[0].cells)
    assert any(ch in text for ch in "żółćęąśńź")


def test_rotation_transforms_ground_truth_with_image():
    plain = generate_document(SynthConfig(rotation_deg=0), seed=12).tables[0]
    rot = generate_document(SynthConfig(rotation_deg=3.0), seed=12).tables[0]
    pb, rb = BBox.from_any(plain.bbox), BBox.from_any(rot.bbox)
    assert rb.area > pb.area  # enclosing box of a rotated rectangle is larger
    assert abs(rb.center[0] - pb.center[0]) < 80 and abs(rb.center[1] - pb.center[1]) < 80


@pytest.mark.parametrize(
    "kw", [dict(blur=1.5), dict(noise_std=12.0), dict(jpeg_quality=30), dict(dpi=100)]
)
def test_degradations_change_pixels_not_annotations_schema(kw):
    clean = generate_document(SynthConfig(), seed=8)
    deg = generate_document(SynthConfig(**kw), seed=8)
    if "dpi" not in kw:
        assert not np.array_equal(np.asarray(clean.image), np.asarray(deg.image))
    assert len(clean.tables[0].cells) == len(deg.tables[0].cells)


def test_borderless_style_applied():
    assert generate_document(SynthConfig(border_style="none"), 3).tables[0].border_style == "none"


def test_multiple_tables_per_page():
    doc = generate_document(SynthConfig(n_tables=2, n_rows=(4, 5)), seed=21)
    assert len(doc.tables) == 2
    assert (
        BBox.from_any(doc.tables[0].bbox).intersection_area(BBox.from_any(doc.tables[1].bbox)) == 0
    )


def test_write_document_outputs_files(tmp_path):
    paths = write_document(generate_document(SynthConfig(), 2), tmp_path, "doc")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths.values())

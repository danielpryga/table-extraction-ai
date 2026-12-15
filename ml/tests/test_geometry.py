import pytest

from ml.geometry import BBox, nms, pdf_rect_to_pixels, pixels_to_pdf_rect, union_all


def test_iou_known_values():
    a, b = BBox(0, 0, 10, 10), BBox(5, 0, 15, 10)
    assert a.iou(b) == pytest.approx(50 / 150)
    assert a.iou(a) == 1.0
    assert a.iou(BBox(20, 20, 30, 30)) == 0.0


def test_touching_boxes_do_not_intersect():
    assert BBox(0, 0, 10, 10).intersection(BBox(10, 0, 20, 10)) is None


def test_overlap_fraction_is_asymmetric():
    small, big = BBox(2, 2, 4, 4), BBox(0, 0, 10, 10)
    assert small.overlap_fraction(big) == 1.0
    assert big.overlap_fraction(small) == pytest.approx(0.04)


def test_invalid_box_rejected_and_from_any_normalises():
    with pytest.raises(ValueError):
        BBox(5, 5, 1, 1)
    assert BBox.from_any([5, 5, 1, 1]) == BBox(1, 1, 5, 5)


def test_scale_clip_union():
    b = BBox(10, 20, 30, 40)
    assert b.scale(2) == BBox(20, 40, 60, 80)
    assert b.pad(5).clip(32, 100) == BBox(5, 15, 32, 45)
    assert union_all([b, BBox(0, 0, 5, 5)]) == BBox(0, 0, 30, 40)
    assert union_all([]) is None


def test_pdf_pixel_roundtrip_and_orientation():
    # a box at the top of an 800pt page maps to small y in pixel space
    box = pdf_rect_to_pixels(100, 700, 200, 750, page_height_pt=800, scale=2.0)
    assert box == BBox(200, 100, 400, 200)
    assert pixels_to_pdf_rect(box, 800, 2.0) == pytest.approx((100, 700, 200, 750))


def test_nms_keeps_highest_score_and_separates_distinct_boxes():
    boxes = [BBox(0, 0, 10, 10), BBox(1, 1, 11, 11), BBox(50, 50, 60, 60)]
    assert nms(boxes, [0.6, 0.9, 0.7], 0.5) == [1, 2]

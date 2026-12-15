"""Bounding box geometry. All boxes are (x0, y0, x1, y1), top-left origin, in pixels."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid bbox (x1<x0 or y1<y0): {self}")

    @classmethod
    def from_any(cls, v: Sequence[float]) -> BBox:
        x0, y0, x1, y1 = (float(c) for c in v)
        return cls(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    def intersection(self, other: BBox) -> BBox | None:
        x0, y0 = max(self.x0, other.x0), max(self.y0, other.y0)
        x1, y1 = min(self.x1, other.x1), min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return BBox(x0, y0, x1, y1)

    def intersection_area(self, other: BBox) -> float:
        i = self.intersection(other)
        return i.area if i else 0.0

    def iou(self, other: BBox) -> float:
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def overlap_fraction(self, other: BBox) -> float:
        """Fraction of *self* covered by *other* (0..1)."""
        return self.intersection_area(other) / self.area if self.area > 0 else 0.0

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x0, other.x0), min(self.y0, other.y0),
            max(self.x1, other.x1), max(self.y1, other.y1),
        )  # fmt: skip

    def scale(self, sx: float, sy: float | None = None) -> BBox:
        sy = sx if sy is None else sy
        return BBox(self.x0 * sx, self.y0 * sy, self.x1 * sx, self.y1 * sy)

    def translate(self, dx: float, dy: float) -> BBox:
        return BBox(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)

    def pad(self, p: float) -> BBox:
        return BBox(self.x0 - p, self.y0 - p, self.x1 + p, self.y1 + p)

    def clip(self, width: float, height: float) -> BBox:
        return BBox(
            min(max(self.x0, 0), width), min(max(self.y0, 0), height),
            min(max(self.x1, 0), width), min(max(self.y1, 0), height),
        )  # fmt: skip


def union_all(boxes: Iterable[BBox]) -> BBox | None:
    out: BBox | None = None
    for b in boxes:
        out = b if out is None else out.union(b)
    return out


def pdf_rect_to_pixels(
    left: float, bottom: float, right: float, top: float, page_height_pt: float, scale: float
) -> BBox:
    """Convert a PDF rect (points, bottom-left origin) to pixels (top-left origin).

    ``scale`` is pixels per PDF point (dpi / 72).
    """
    return BBox(
        left * scale,
        (page_height_pt - top) * scale,
        right * scale,
        (page_height_pt - bottom) * scale,
    )


def pixels_to_pdf_rect(
    box: BBox, page_height_pt: float, scale: float
) -> tuple[float, float, float, float]:
    """Inverse of :func:`pdf_rect_to_pixels`; returns (left, bottom, right, top) in points."""
    return (
        box.x0 / scale,
        page_height_pt - box.y1 / scale,
        box.x1 / scale,
        page_height_pt - box.y0 / scale,
    )


def nms(boxes: Sequence[BBox], scores: Sequence[float], iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices ordered by descending score."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    for i in order:
        if all(boxes[i].iou(boxes[j]) <= iou_threshold for j in keep):
            keep.append(i)
    return keep

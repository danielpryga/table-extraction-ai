"""Classical (non-learned) table detector: ruling-line morphology + connected components.

This is the *baseline* for the benchmark. It only finds tables that have visible ruling lines, so
borderless tables are expected misses. The score is a heuristic in 0..1 (line-grid density), not
a calibrated probability.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ml.geometry import BBox
from ml.types import Detection


class ClassicalTableDetector:
    def __init__(
        self, min_area_frac: float = 0.01, line_frac: float = 0.025, min_lines: int = 3
    ) -> None:
        self.min_area_frac = min_area_frac
        self.line_frac = line_frac
        self.min_lines = min_lines

    def detect(self, image: Image.Image) -> list[Detection]:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        ink = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
        )
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * self.line_frac)), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * self.line_frac))))
        horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk)
        vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
        lines = cv2.add(horiz, vert)
        # Bridge small gaps so one table's lines form one component.
        lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
        n, _, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        out: list[Detection] = []
        for i in range(1, n):
            x, y, bw, bh, _area = stats[i]
            if bw * bh < self.min_area_frac * w * h or bw < 40 or bh < 25:
                continue
            roi_h, roi_v = horiz[y : y + bh, x : x + bw], vert[y : y + bh, x : x + bw]
            n_h = self._count_lines(roi_h, axis=1)
            n_v = self._count_lines(roi_v, axis=0)
            if n_h + n_v < self.min_lines:
                continue
            density = float((roi_h > 0).sum() + (roi_v > 0).sum()) / (bw * bh)
            out.append(
                Detection(BBox(x, y, x + bw, y + bh).clip(w, h), min(1.0, density * 20), "table")
            )
        return sorted(out, key=lambda d: (d.bbox.y0, d.bbox.x0))

    @staticmethod
    def _count_lines(mask: np.ndarray, axis: int) -> int:
        """Number of distinct line runs along the given projection axis."""
        proj = (mask > 0).sum(axis=axis) > (0.5 * mask.shape[axis])
        return (
            int(np.count_nonzero(np.diff(np.concatenate([[False], proj])) == 1))
            if proj.any()
            else 0
        )

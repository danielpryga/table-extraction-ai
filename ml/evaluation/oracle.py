"""Ground-truth 'oracle' detector/recogniser: isolate one pipeline stage by perfecting the others."""

from __future__ import annotations

from ml.geometry import BBox
from ml.types import Detection, StructureElement


class GTDetector:
    def __init__(self, doc) -> None:
        self.boxes = [BBox.from_any(t.bbox) for t in doc.tables]

    def detect(self, image):
        return [Detection(b, 0.99) for b in self.boxes]


class GTRecognizer:
    def __init__(self, doc) -> None:
        self.gt = doc.tables

    def recognize(self, image, table_bbox):
        t = max(self.gt, key=lambda t: BBox.from_any(t.bbox).iou(table_bbox))
        els = [StructureElement("table row", BBox.from_any(b), 0.99) for b in t.row_boxes]
        els += [StructureElement("table column", BBox.from_any(b), 0.99) for b in t.col_boxes]
        els += [
            StructureElement("table spanning cell", BBox.from_any(c.bbox), 0.99)
            for c in t.cells
            if c.row_span > 1 or c.col_span > 1
        ]
        hdr = [t.bbox[0], t.row_boxes[0][1], t.bbox[2], t.row_boxes[t.header_rows - 1][3]]
        els.append(StructureElement("table column header", BBox.from_any(hdr), 0.99))
        return els

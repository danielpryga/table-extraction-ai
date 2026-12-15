"""Training datasets built from the synthetic generator, in the DETR target format TATR expects.

Detection: whole page image, one ``table`` box per table.
Structure: image cropped around one table (+padding); rows, columns, column header, projected
row headers and spanning cells as boxes. Targets are normalised ``(cx, cy, w, h)`` relative to the
(resized) image, which is what ``TableTransformerForObjectDetection`` expects for ``labels``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ml.datasets.synthetic import GTTable, SynthConfig, generate_document

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

#: Label names must match the checkpoint's ``config.id2label``; ids are resolved at train time.
STRUCTURE_LABELS = {
    "table": "table",
    "column": "table column",
    "row": "table row",
    "header": "table column header",
    "projected": "table projected row header",
    "span": "table spanning cell",
}


def sample_config(seed: int, language_mix: tuple[str, ...] = ("en", "pl")) -> SynthConfig:
    """Seed-determined, varied document settings (borders, fonts, header depth, mild degradation)."""
    r = random.Random(seed * 7919 + 13)  # nosec B311 - deterministic sampling
    scanned = r.random() < 0.3
    return SynthConfig(
        language=r.choice(language_mix),
        border_style=r.choice(["full", "horizontal", "none"]),
        multilevel_header=r.random() < 0.4,
        row_groups=r.random() < 0.3,
        font_style="random",
        scanned=scanned,
        rotation_deg=r.uniform(-1.5, 1.5) if scanned else 0.0,
        blur=r.uniform(0, 0.8) if scanned else 0.0,
        noise_std=r.uniform(0, 8) if scanned else 0.0,
        jpeg_quality=r.choice([None, 85, 70]) if scanned else None,
        dpi=r.choice([150, 200]),
    )


def _union(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def structure_boxes(t: GTTable) -> list[tuple[str, list[float]]]:
    """(role, [x0,y0,x1,y1]) in page pixels for one table."""
    out: list[tuple[str, list[float]]] = [("table", t.bbox)]
    out += [("column", b) for b in t.col_boxes]
    out += [("row", b) for b in t.row_boxes]
    header = [c.bbox for c in t.cells if c.row < t.header_rows]
    if header:
        out.append(("header", _union(header)))
    for c in t.cells:
        if c.row >= t.header_rows and c.col_span == t.n_cols and t.n_cols > 1:
            out.append(("projected", c.bbox))
        elif c.row_span > 1 or c.col_span > 1:
            out.append(("span", c.bbox))
    return out


@dataclass(slots=True)
class Sample:
    image: Image.Image
    boxes: list[list[float]]  # pixels, in `image` coordinates
    labels: list[int]
    doc_id: str


class SyntheticTATRDataset(torch.utils.data.Dataset):
    """Deterministic dataset: ``seeds`` fully determine the content (document-level split unit)."""

    def __init__(
        self,
        seeds: list[int],
        task: str,
        label2id: dict[str, int],
        max_side: int,
        padding: int = 20,
    ):
        if task not in ("detection", "structure"):
            raise ValueError("task must be 'detection' or 'structure'")
        self.seeds, self.task, self.max_side, self.padding = list(seeds), task, max_side, padding
        self.label2id = label2id
        self._cache: dict[int, list[Sample]] = {}
        self.index: list[
            tuple[int, int]
        ] = []  # (seed, table index) – structure has one sample per table
        for s in self.seeds:
            n = 1 if task == "detection" else len(self._samples(s))
            self.index += [(s, i) for i in range(n)]

    @property
    def doc_ids(self) -> list[str]:
        return [f"synthetic-{s}" for s in self.seeds]

    def _samples(self, seed: int) -> list[Sample]:
        if seed in self._cache:
            return self._cache[seed]
        doc = generate_document(sample_config(seed), seed)
        img = doc.image.convert("RGB")
        out: list[Sample] = []
        if self.task == "detection":
            out.append(
                Sample(
                    img,
                    [t.bbox for t in doc.tables],
                    [self.label2id["table"]] * len(doc.tables),
                    f"synthetic-{seed}",
                )
            )
        else:
            for t in doc.tables:
                x0, y0 = (
                    max(0, int(t.bbox[0]) - self.padding),
                    max(0, int(t.bbox[1]) - self.padding),
                )
                x1, y1 = (
                    min(img.width, int(t.bbox[2]) + self.padding),
                    min(img.height, int(t.bbox[3]) + self.padding),
                )
                crop = img.crop((x0, y0, x1, y1))
                boxes, labels = [], []
                for role, b in structure_boxes(t):
                    boxes.append([b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0])
                    labels.append(self.label2id[STRUCTURE_LABELS[role]])
                out.append(Sample(crop, boxes, labels, f"synthetic-{seed}"))
        self._cache[seed] = out
        return out

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        seed, k = self.index[i]
        s = self._samples(seed)[k]
        k_scale = self.max_side / max(s.image.size)
        w, h = max(1, round(s.image.width * k_scale)), max(1, round(s.image.height * k_scale))
        arr = (
            np.asarray(s.image.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
            - MEAN
        ) / STD
        boxes = torch.tensor(s.boxes, dtype=torch.float32).reshape(-1, 4)
        boxes = boxes * torch.tensor([k_scale] * 4)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
        cxcywh = torch.stack(
            [(boxes[:, 0] + boxes[:, 2]) / 2 / w, (boxes[:, 1] + boxes[:, 3]) / 2 / h,
             (boxes[:, 2] - boxes[:, 0]) / w, (boxes[:, 3] - boxes[:, 1]) / h], dim=1)  # fmt: skip
        keep = (cxcywh[:, 2] > 1e-4) & (cxcywh[:, 3] > 1e-4)
        return {
            "pixel_values": torch.from_numpy(arr.transpose(2, 0, 1)),
            "class_labels": torch.tensor(s.labels, dtype=torch.long)[keep],
            "boxes": cxcywh[keep],
        }


def collate(batch: list[dict]) -> dict:
    """Pad to the largest image in the batch and build the matching ``pixel_mask``."""
    H = max(b["pixel_values"].shape[1] for b in batch)
    W = max(b["pixel_values"].shape[2] for b in batch)
    px = torch.zeros(len(batch), 3, H, W)
    mask = torch.zeros(len(batch), H, W, dtype=torch.long)
    labels = []
    for i, b in enumerate(batch):
        _, h, w = b["pixel_values"].shape
        px[i, :, :h, :w] = b["pixel_values"]
        mask[i, :h, :w] = 1
        # Rescale targets from the real image to the padded canvas (the convention of HF's DETR
        # image processor when it pads a batch), so the loss matches the unmasked region.
        box = b["boxes"] * torch.tensor([w / W, h / H, w / W, h / H])
        labels.append({"class_labels": b["class_labels"], "boxes": box})
    return {"pixel_values": px, "pixel_mask": mask, "labels": labels}

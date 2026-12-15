"""Shared data structures passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from PIL import Image

from ml.geometry import BBox


class DocumentKind(StrEnum):
    NATIVE_PDF = "native_pdf"
    SCANNED_PDF = "scanned_pdf"
    HYBRID_PDF = "hybrid_pdf"
    IMAGE = "image"


class DataType(StrEnum):
    EMPTY = "empty"
    TEXT = "text"
    INTEGER = "integer"
    DECIMAL = "decimal"
    CURRENCY = "currency"
    PERCENTAGE = "percentage"
    DATE = "date"


@dataclass(slots=True)
class Word:
    text: str
    bbox: BBox
    confidence: float  # 0..1; native PDF text is 1.0 by definition
    source: str  # "native" | "tesseract" | "paddleocr"


@dataclass(slots=True)
class PageImage:
    """A rendered page. ``dpi`` is the resolution of ``image``; boxes use its pixel space."""

    page_index: int
    image: Image.Image
    dpi: float
    native_words: list[Word] = field(default_factory=list)
    has_text_layer: bool = False


@dataclass(slots=True)
class Detection:
    bbox: BBox
    score: float
    label: str = "table"


@dataclass(slots=True)
class StructureElement:
    label: str  # table row / table column / table column header / table projected row header / table spanning cell
    bbox: BBox
    score: float


@dataclass(slots=True)
class Cell:
    row: int
    col: int
    row_span: int
    col_span: int
    bbox: BBox
    text: str = ""
    confidence: float = 0.0
    is_header: bool = False
    is_row_header: bool = False
    data_type: DataType = DataType.EMPTY
    value: Any = None
    needs_review: bool = False
    review_reasons: list[str] = field(default_factory=list)
    word_count: int = 0


@dataclass(slots=True)
class ExtractedTable:
    page_index: int
    bbox: BBox  # in page pixel space
    detection_score: float
    n_rows: int
    n_cols: int
    cells: list[Cell]
    header_rows: int = 0
    structure_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    column_types: list[DataType] = field(default_factory=list)

    def grid(self) -> list[list[Cell | None]]:
        """Dense grid; positions covered by a span hold ``None`` except the anchor cell."""
        g: list[list[Cell | None]] = [[None] * self.n_cols for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c
        return g

    def to_rows(self) -> list[list[str]]:
        return [[c.text if c else "" for c in row] for row in self.grid()]

    @property
    def review_count(self) -> int:
        return sum(1 for c in self.cells if c.needs_review)

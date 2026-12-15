"""Pydantic request/response models for the v1 API."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OcrEngineName = Literal["auto", "native", "tesseract", "paddleocr"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ProcessingOptions(BaseModel):
    ocr_engine: OcrEngineName = "auto"
    languages: list[Literal["en", "pl"]] = Field(default=["en"], min_length=1)
    detector: Literal["tatr", "classical"] = "tatr"
    pages: str | None = Field(default=None, description="1-based page ranges, e.g. '1-3,5'")
    dpi: float = Field(default=200.0, ge=72, le=400)
    detection_threshold: float = Field(default=0.7, ge=0.05, le=0.99)
    structure_threshold: float = Field(default=0.6, ge=0.05, le=0.99)
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    deskew: bool = True
    detect_orientation: bool = True
    perspective: bool = False
    denoise: Literal["none", "median", "nlm"] = "none"
    contrast: bool = False
    adaptive_threshold: bool = False
    morphology: Literal["none", "open", "close"] = "none"

    @field_validator("pages")
    @classmethod
    def _valid_pages(cls, v: str | None) -> str | None:
        if (
            v is not None
            and v.strip()
            and not re.fullmatch(r"\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*", v)
        ):
            raise ValueError("Use page ranges like '1-3,5'")
        return v.strip() or None if v else None


def parse_page_ranges(
    spec: str | None, n_pages: int | None = None, limit: int = 1000
) -> list[int] | None:
    """'1-3,5' -> [0, 1, 2, 4] (0-based). Returns None for 'all pages'."""
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        if lo < 1 or hi < lo or hi - lo > limit:
            raise ValueError(f"Invalid page range '{part.strip()}'")
        out.extend(range(lo - 1, hi))
    seen = sorted(set(out))
    if n_pages is not None and seen and seen[-1] >= n_pages:
        raise ValueError(f"Page {seen[-1] + 1} is beyond the document ({n_pages} pages)")
    return seen


class DocumentOut(ORM):
    id: str
    filename: str
    mime: str
    size_bytes: int
    kind: str | None
    n_pages: int | None
    created_at: datetime


class JobOut(ORM):
    id: str
    document_id: str
    status: str
    progress: float
    message: str | None
    error: str | None
    error_code: str | None
    attempts: int
    model_version: str | None
    reprocess_of: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    config: dict[str, Any]
    filename: str | None = None
    n_tables: int | None = None


class UploadResponse(BaseModel):
    document: DocumentOut
    job: JobOut


class PageOut(ORM):
    page_index: int
    width: int
    height: int
    dpi: float
    has_text_layer: bool
    ocr_engine: str | None
    geometry: dict[str, Any]


class WordOut(BaseModel):
    text: str
    bbox: list[float]
    confidence: float
    source: str


class CellOut(ORM):
    id: str
    row: int
    col: int
    row_span: int
    col_span: int
    bbox: list[float]
    text: str
    original_text: str
    confidence: float
    is_header: bool
    is_row_header: bool
    data_type: str
    needs_review: bool
    review_reasons: list[str]


class TableSummary(ORM):
    id: str
    job_id: str
    document_id: str
    page_index: int
    bbox: list[float]
    detection_score: float
    structure_score: float
    n_rows: int
    n_cols: int
    header_rows: int
    column_types: list[str]
    warnings: list[str]
    corrected: bool
    version: int
    review_count: int = 0


class TableOut(TableSummary):
    cells: list[CellOut]


class DocumentDetail(DocumentOut):
    pages: list[PageOut]
    jobs: list[JobOut]


class CellIn(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    text: str = Field(default="", max_length=10_000)
    is_header: bool = False
    is_row_header: bool = False
    bbox: list[float] | None = None
    id: str | None = None


class TableUpdate(BaseModel):
    """Full replacement of a table's grid (the editor sends its whole state)."""

    n_rows: int = Field(ge=1, le=2000)
    n_cols: int = Field(ge=1, le=200)
    header_rows: int = Field(ge=0)
    cells: list[CellIn] = Field(min_length=1, max_length=50_000)
    expected_version: int | None = None

    @model_validator(mode="after")
    def _header_in_range(self) -> TableUpdate:
        if self.header_rows > self.n_rows:
            raise ValueError("header_rows cannot exceed n_rows")
        return self


class CellPatch(BaseModel):
    text: str | None = Field(default=None, max_length=10_000)
    is_header: bool | None = None
    needs_review: bool | None = None


class ExportRequest(BaseModel):
    format: Literal["xlsx", "csv", "json", "html", "md", "parquet"]
    table_ids: list[str] | None = Field(
        default=None, description="Default: all tables of the document"
    )
    language: Literal["en", "pl"] | None = None


class ExportOut(ORM):
    id: str
    document_id: str
    table_ids: list[str]
    format: str
    filename: str
    size_bytes: int
    created_at: datetime


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody

"""End-to-end orchestration: analysis -> preprocessing -> detection -> structure -> OCR -> cells.

Used by the Celery worker, the benchmark CLI and the tests. Model objects are injectable so unit
tests can substitute fakes; real runs lazily construct the Table Transformer wrappers.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
from PIL import Image

from ml.documents import DocumentLimits, load_document
from ml.ocr import OCREngine, OCRUnavailableError, get_ocr_engine
from ml.ocr.base import crop_words_to_page
from ml.preprocessing import PreprocessConfig, apply_geometric, apply_photometric
from ml.reconstruction import annotate_types, assign_words, build_grid
from ml.types import Detection, DocumentKind, ExtractedTable, PageImage, StructureElement, Word


class ProcessingCancelled(Exception):
    pass


@dataclass(slots=True)
class PipelineConfig:
    device: str = "cpu"
    dpi: float = 200.0
    detection_threshold: float = 0.7
    structure_threshold: float = 0.6
    detector: str = "tatr"  # tatr | classical
    ocr_engine: str = "auto"  # auto | native | tesseract | paddleocr
    languages: list[str] = field(default_factory=lambda: ["en"])
    min_confidence: float = 0.6
    pages: list[int] | None = None  # 0-based; None = all
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    limits: DocumentLimits = field(default_factory=DocumentLimits)


@dataclass(slots=True)
class PageResult:
    page_index: int
    width: int
    height: int
    dpi: float
    image: Image.Image = field(repr=False)  # working image (original is never modified)
    tables: list[ExtractedTable]
    words: list[Word]
    detections: list[Detection]
    ocr_engine: str
    geometry: dict[str, Any]
    timings: dict[str, float]


@dataclass(slots=True)
class DocumentResult:
    kind: DocumentKind
    n_pages: int
    pages: list[PageResult]
    timings: dict[str, float]
    peak_rss_mb: float


ProgressFn = Callable[[float, str], None]


class TableExtractionPipeline:
    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector: Any = None,
        recognizer: Any = None,
        ocr: OCREngine | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self._detector = detector
        self._recognizer = recognizer
        self._ocr = ocr

    # --- lazily built components ------------------------------------------------------------
    @property
    def detector(self) -> Any:
        if self._detector is None:
            if self.config.detector == "classical":
                from ml.models.classical import ClassicalTableDetector

                self._detector = ClassicalTableDetector()
            else:
                from ml.models import TableDetector

                self._detector = TableDetector(self.config.device, self.config.detection_threshold)
        return self._detector

    @property
    def recognizer(self) -> Any:
        if self._recognizer is None:
            from ml.models import TableStructureRecognizer

            self._recognizer = TableStructureRecognizer(
                self.config.device, self.config.structure_threshold
            )
        return self._recognizer

    def _ocr_for(self, page: PageImage) -> tuple[str, OCREngine | None]:
        """Choose the engine for a page. Native text is always preferred over OCR."""
        want = self.config.ocr_engine
        if page.has_text_layer and want in ("auto", "native"):
            return "native", None
        if want == "native":
            raise OCRUnavailableError("Page has no embedded text; native extraction is impossible")
        if self._ocr is not None:
            return self._ocr.name, self._ocr
        order = ["tesseract", "paddleocr"] if want == "auto" else [want]
        errors = []
        for name in order:
            try:
                self._ocr = get_ocr_engine(name)
                return name, self._ocr
            except (OCRUnavailableError, ImportError) as exc:
                errors.append(f"{name}: {exc}")
        raise OCRUnavailableError(
            "No OCR engine available for scanned content (" + "; ".join(errors) + ")"
        )

    # --- public API ----------------------------------------------------------------------------
    def process_document(
        self,
        source: bytes | str | Path,
        progress: ProgressFn | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> DocumentResult:
        t0 = time.perf_counter()
        doc = load_document(source, self.config.limits)
        proc = psutil.Process()
        peak = proc.memory_info().rss
        try:
            indices = (
                self.config.pages if self.config.pages is not None else list(range(doc.n_pages))
            )
            results: list[PageResult] = []
            for n, page in enumerate(
                doc.render_pages(self.config.dpi, indices, self.config.limits)
            ):
                if should_cancel and should_cancel():
                    raise ProcessingCancelled()
                if progress:
                    progress(n / max(len(indices), 1), f"Processing page {page.page_index + 1}")
                results.append(self.process_page(page, should_cancel))
                peak = max(peak, proc.memory_info().rss)
            if progress:
                progress(1.0, "Done")
            return DocumentResult(
                doc.kind, doc.n_pages, results, {"total_s": time.perf_counter() - t0}, peak / 2**20
            )
        finally:
            doc.close()

    def process_page(
        self, page: PageImage, should_cancel: Callable[[], bool] | None = None
    ) -> PageResult:
        cfg, timings = self.config, {}
        t = time.perf_counter()
        engine_name, engine = self._ocr_for(page)

        geo: dict[str, object]
        if page.has_text_layer:
            # Native text lives in the rendered image's coordinate space: geometry must not change.
            work, dpi, geo = page.image, page.dpi, {"skipped": "native text layer"}
            words = list(page.native_words)
        else:
            work, dpi, info = apply_geometric(page.image, page.dpi, cfg.preprocess)
            geo = {"rotation_deg": info.rotation_deg, "deskew_deg": info.deskew_deg,
                   "perspective": info.perspective_applied, "scale": info.scale}  # fmt: skip
            words = []
        model_input = apply_photometric(work, cfg.preprocess)
        timings["preprocess_s"] = time.perf_counter() - t

        t = time.perf_counter()
        detections = self.detector.detect(model_input)
        timings["detect_s"] = time.perf_counter() - t

        tables: list[ExtractedTable] = []
        t_struct = t_ocr = 0.0
        for det in detections:
            if should_cancel and should_cancel():
                raise ProcessingCancelled()
            t = time.perf_counter()
            elements: list[StructureElement] = self.recognizer.recognize(model_input, det.bbox)
            table = build_grid(elements, det.bbox, page.page_index, det.score)
            t_struct += time.perf_counter() - t
            if not table.cells:
                tables.append(table)
                continue
            t = time.perf_counter()
            if engine is not None:
                words_in = self._ocr_table(engine, model_input, table)
                words.extend(words_in)
            else:
                words_in = [w for w in words if table.bbox.pad(4).intersection_area(w.bbox) > 0]
            assign_words(table, words_in, cfg.min_confidence)
            table.column_types = annotate_types(table, cfg.languages[0])
            t_ocr += time.perf_counter() - t
            tables.append(table)
        timings.update(structure_s=t_struct, ocr_assign_s=t_ocr)
        return PageResult(page.page_index, work.width, work.height, dpi, work, tables, words,
                          detections, engine_name, geo, timings)  # fmt: skip

    def _ocr_table(
        self, engine: OCREngine, image: Image.Image, table: ExtractedTable
    ) -> list[Word]:
        box = table.bbox.pad(6).clip(*image.size)
        origin = (int(box.x0), int(box.y0))
        crop = image.crop((origin[0], origin[1], int(box.x1), int(box.y1)))
        if engine.word_level:
            return crop_words_to_page(engine.recognize(crop, self.config.languages), origin)
        # Line-level engines can merge neighbouring columns into one line. OCR the table once (fast),
        # keep lines that sit inside a single cell, and re-OCR only the cells a line straddles.
        lines = crop_words_to_page(engine.recognize(crop, self.config.languages), origin)
        keep: list[Word] = []
        redo: set[int] = set()
        for ln in lines:
            hits = [(ln.bbox.overlap_fraction(c.bbox), i) for i, c in enumerate(table.cells)]
            hits = [h for h in hits if h[0] > 0.15]
            if len(hits) == 1 or (hits and max(hits)[0] >= 0.85):
                keep.append(ln)
            else:
                redo.update(i for _, i in hits)
        for i in sorted(redo):
            cb = table.cells[i].bbox.clip(*image.size)
            if cb.width < 4 or cb.height < 4:
                continue
            sub = image.crop(tuple(float(int(v)) for v in cb.to_list()))  # type: ignore[arg-type]
            keep.extend(
                crop_words_to_page(
                    engine.recognize(sub, self.config.languages), (int(cb.x0), int(cb.y0))
                )
            )
        # A straddling line was dropped above; re-OCR'd cell words replace it (no duplicates).
        return keep

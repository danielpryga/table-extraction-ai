"""Synthetic table document generator with exact ground truth.

A table is laid out once in PDF points (top-left origin), rendered to a native-text PDF with
reportlab, rasterised with PDFium, optionally degraded (rotation / blur / noise / JPEG / dpi), and
the ground-truth boxes are transformed with the *same* affine matrix. Everything is seeded.
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE_W, PAGE_H = 595.0, 842.0  # A4 in points

_FONT_CANDIDATES: dict[str, list[str]] = {
    "sans": ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/Library/Fonts/Arial.ttf"],
    "serif": ["C:/Windows/Fonts/times.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/Library/Fonts/Times New Roman.ttf"],
    "mono": ["C:/Windows/Fonts/cour.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/Library/Fonts/Courier New.ttf"],
}  # fmt: skip
_registered: dict[str, str] = {}

WORDS = {
    "en": ["Alpha", "Beta", "Gamma", "Delta", "North", "South", "East", "West", "Retail", "Energy",
           "Health", "Transport", "Services", "Software", "Hardware", "Marketing", "Research"],
    "pl": ["Żółć", "Gęś", "Łódź", "Wrocław", "Kraków", "Gdańsk", "Śląsk", "Usługi", "Energia",
           "Transport", "Sprzedaż", "Zakupy", "Badania", "Oprogramowanie", "Produkcja", "Zdrowie"],
}  # fmt: skip
HEADERS = {
    "en": {"text": "Category", "int": "Units", "money": "Revenue", "pct": "Margin", "date": "Date",
           "dec": "Score"},
    "pl": {"text": "Kategoria", "int": "Sztuki", "money": "Przychód", "pct": "Marża", "date": "Data",
           "dec": "Wynik"},
}  # fmt: skip
GROUPS = {"en": ["Q1", "Q2", "Q3", "Totals"], "pl": ["Kwartał 1", "Kwartał 2", "Razem"]}


def register_font(style: str) -> str:
    """Register a Unicode TTF (needed for Polish diacritics). Raises if none is installed."""
    if style in _registered:
        return _registered[style]
    for path in _FONT_CANDIDATES[style]:
        if Path(path).exists():
            name = f"syn-{style}"
            pdfmetrics.registerFont(TTFont(name, path))
            _registered[style] = name
            return name
    raise RuntimeError(f"No Unicode TTF font found for style '{style}'; install DejaVu or Arial")


@dataclass(slots=True)
class SynthConfig:
    language: str = "en"  # en | pl
    n_rows: tuple[int, int] = (5, 12)
    n_cols: tuple[int, int] = (3, 6)
    border_style: str = "random"  # full | horizontal | none | random
    multilevel_header: bool | None = None  # None = random
    row_groups: bool | None = None
    font_style: str = "random"  # sans | serif | mono | random
    font_size: tuple[float, float] = (8.0, 11.0)
    n_tables: int = 1
    dpi: int = 200
    rotation_deg: float = 0.0
    blur: float = 0.0
    noise_std: float = 0.0
    jpeg_quality: int | None = None
    scanned: bool = False  # embed the degraded raster as an image-only PDF


@dataclass(slots=True)
class GTCell:
    row: int
    col: int
    row_span: int
    col_span: int
    bbox: list[float]
    text: str
    is_header: bool


@dataclass(slots=True)
class GTTable:
    bbox: list[float]
    n_rows: int
    n_cols: int
    header_rows: int
    row_boxes: list[list[float]]
    col_boxes: list[list[float]]
    cells: list[GTCell]
    border_style: str


@dataclass(slots=True)
class SyntheticDocument:
    pdf_bytes: bytes
    image: Image.Image  # rasterised (and degraded) first page
    dpi: float
    tables: list[GTTable]
    meta: dict = field(default_factory=dict)

    def annotation(self) -> dict:
        return {"dpi": self.dpi, "image_size": list(self.image.size), "meta": self.meta,
                "tables": [asdict(t) for t in self.tables]}  # fmt: skip


def _cell_text(kind: str, rng: random.Random, lang: str) -> str:
    if kind == "text":
        return rng.choice(WORDS[lang])
    if kind == "int":
        return f"{rng.randint(1, 9999):,}".replace(",", " " if lang == "pl" else ",")
    if kind == "money":
        v = rng.uniform(100, 99999)
        return f"{v:,.2f} zł".replace(",", " ").replace(".", ",") if lang == "pl" else f"${v:,.2f}"
    if kind == "pct":
        s = f"{rng.uniform(0, 60):.1f}%"
        return s.replace(".", ",") if lang == "pl" else s
    if kind == "date":
        y, m, d = rng.randint(2019, 2025), rng.randint(1, 12), rng.randint(1, 28)
        return f"{d:02d}.{m:02d}.{y}" if lang == "pl" else f"{y}-{m:02d}-{d:02d}"
    s = f"{rng.uniform(0, 100):.2f}"
    return s.replace(".", ",") if lang == "pl" else s


def _layout_table(cfg: SynthConfig, rng: random.Random, y_top: float, font: str, fs: float) -> dict:
    lang = cfg.language
    n_cols = rng.randint(*cfg.n_cols)
    n_body = rng.randint(*cfg.n_rows)
    kinds = ["text"] + [
        rng.choice(["int", "money", "pct", "date", "dec"]) for _ in range(n_cols - 1)
    ]
    multi = cfg.multilevel_header if cfg.multilevel_header is not None else rng.random() < 0.4
    multi = multi and n_cols >= 3
    groups = cfg.row_groups if cfg.row_groups is not None else rng.random() < 0.3
    border = (
        cfg.border_style
        if cfg.border_style != "random"
        else rng.choice(["full", "horizontal", "none"])
    )

    header_rows = 2 if multi else 1
    n_rows = header_rows + n_body
    grid: list[list[str]] = [[""] * n_cols for _ in range(n_rows)]
    spans: dict[tuple[int, int], tuple[int, int]] = {}  # anchor -> (row_span, col_span)

    names = [HEADERS[lang][k] if k != "text" else HEADERS[lang]["text"] for k in kinds]
    # make header names unique-ish
    for i, n in enumerate(names):
        grid[header_rows - 1][i] = n
    if multi:
        c = 1
        gi = 0
        while c < n_cols:
            span = min(rng.randint(2, 3), n_cols - c)
            grid[0][c] = GROUPS[lang][gi % len(GROUPS[lang])]
            if span > 1:
                spans[(0, c)] = (1, span)
            c += span
            gi += 1
        grid[0][0] = names[0]
        grid[header_rows - 1][0] = ""
        spans[(0, 0)] = (2, 1)  # first header cell spans both header rows
    for r in range(header_rows, n_rows):
        for c in range(n_cols):
            grid[r][c] = _cell_text(kinds[c], rng, lang)
    if groups and n_body >= 4:
        r = header_rows
        while r + 1 < n_rows:
            span = min(rng.randint(2, 3), n_rows - r)
            if span > 1:
                spans[(r, 0)] = (span, 1)
            r += span

    covered = set()
    for (r, c), (rs, cs) in spans.items():
        for rr in range(r, r + rs):
            for cc in range(c, c + cs):
                if (rr, cc) != (r, c):
                    covered.add((rr, cc))
                    grid[rr][cc] = ""

    pad_x, pad_y = 5.0, 3.5
    w = lambda t: pdfmetrics.stringWidth(t, font, fs)  # noqa: E731
    col_w = [pad_x * 2 + 10.0] * n_cols
    for (r, c), (_rs, cs) in [
        ((r, c), spans.get((r, c), (1, 1))) for r in range(n_rows) for c in range(n_cols)
    ]:
        if (r, c) in covered or not grid[r][c]:
            continue
        need = (w(grid[r][c]) + 2 * pad_x) / cs
        for cc in range(c, c + cs):
            col_w[cc] = max(col_w[cc], need)
    total = sum(col_w)
    max_w = PAGE_W - 80
    if total > max_w:
        col_w = [x * max_w / total for x in col_w]
        total = max_w
    row_h = fs + 2 * pad_y
    x0 = (PAGE_W - total) / 2 + rng.uniform(-10, 10)
    xs = [x0]
    for cw in col_w:
        xs.append(xs[-1] + cw)
    ys = [y_top + i * row_h for i in range(n_rows + 1)]
    return dict(grid=grid, spans=spans, covered=covered, xs=xs, ys=ys, header_rows=header_rows,
                border=border, kinds=kinds, n_rows=n_rows, n_cols=n_cols, pad_x=pad_x, pad_y=pad_y)  # fmt: skip


def _draw_table(c: canvas.Canvas, t: dict, font: str, fs: float) -> None:
    xs, ys, border = t["xs"], t["ys"], t["border"]
    c.setLineWidth(0.6)
    c.setFont(font, fs)
    y = lambda v: PAGE_H - v  # noqa: E731
    x_left, x_right = xs[0], xs[-1]
    if border == "full":
        for r in range(t["n_rows"]):
            for col in range(t["n_cols"]):
                if (r, col) in t["covered"]:
                    continue
                rs, cs = t["spans"].get((r, col), (1, 1))
                c.rect(
                    xs[col],
                    y(ys[r + rs]),
                    xs[col + cs] - xs[col],
                    ys[r + rs] - ys[r],
                    stroke=1,
                    fill=0,
                )
    elif border == "horizontal":
        for r in (0, t["header_rows"], t["n_rows"]):
            c.line(x_left, y(ys[r]), x_right, y(ys[r]))
    for r in range(t["n_rows"]):
        for col in range(t["n_cols"]):
            txt = t["grid"][r][col]
            if (r, col) in t["covered"] or not txt:
                continue
            rs, cs = t["spans"].get((r, col), (1, 1))
            cx0, cx1, cy0, cy1 = xs[col], xs[col + cs], ys[r], ys[r + rs]
            base = y((cy0 + cy1) / 2) - fs * 0.35
            is_hdr = r < t["header_rows"]
            numeric = t["kinds"][col] != "text" and not is_hdr
            if is_hdr and cs > 1:
                c.drawCentredString((cx0 + cx1) / 2, base, txt)
            elif numeric:
                c.drawRightString(cx1 - t["pad_x"], base, txt)
            else:
                c.drawString(cx0 + t["pad_x"], base, txt)


def _gt_for(t: dict) -> GTTable:
    xs, ys = t["xs"], t["ys"]
    cells = []
    for r in range(t["n_rows"]):
        for col in range(t["n_cols"]):
            if (r, col) in t["covered"]:
                continue
            rs, cs = t["spans"].get((r, col), (1, 1))
            cells.append(GTCell(r, col, rs, cs, [xs[col], ys[r], xs[col + cs], ys[r + rs]],
                                t["grid"][r][col], r < t["header_rows"]))  # fmt: skip
    return GTTable(
        bbox=[xs[0], ys[0], xs[-1], ys[-1]], n_rows=t["n_rows"], n_cols=t["n_cols"],
        header_rows=t["header_rows"],
        row_boxes=[[xs[0], ys[i], xs[-1], ys[i + 1]] for i in range(t["n_rows"])],
        col_boxes=[[xs[i], ys[0], xs[i + 1], ys[-1]] for i in range(t["n_cols"])],
        cells=cells, border_style=t["border"],
    )  # fmt: skip


def _transform_box(b: list[float], m: np.ndarray) -> list[float]:
    pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], float)
    out = pts @ m.T
    return [
        float(out[:, 0].min()),
        float(out[:, 1].min()),
        float(out[:, 0].max()),
        float(out[:, 1].max()),
    ]


def _degrade(img: Image.Image, cfg: SynthConfig, rng: random.Random, np_rng: np.random.Generator):
    arr = np.asarray(img.convert("RGB")).copy()
    h, w = arr.shape[:2]
    m = np.array([[1, 0, 0], [0, 1, 0]], float)
    if cfg.rotation_deg:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), cfg.rotation_deg, 1.0)
        arr = cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    if cfg.blur > 0:
        arr = cv2.GaussianBlur(arr, (0, 0), cfg.blur)
    if cfg.noise_std > 0:
        arr = np.clip(arr + np_rng.normal(0, cfg.noise_std, arr.shape), 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    if cfg.jpeg_quality:
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=cfg.jpeg_quality)
        out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return out, m


def generate_document(cfg: SynthConfig, seed: int) -> SyntheticDocument:
    rng = random.Random(seed)  # nosec B311 - deterministic synthetic data, not security
    np_rng = np.random.default_rng(seed)
    style = cfg.font_style if cfg.font_style != "random" else rng.choice(["sans", "serif", "mono"])
    font = register_font(style)
    fs = rng.uniform(*cfg.font_size)

    tables, y = [], 90.0
    for _ in range(cfg.n_tables):
        t = _layout_table(cfg, rng, y, font, fs)
        if t["ys"][-1] > PAGE_H - 50:
            break
        tables.append(t)
        y = t["ys"][-1] + 60.0
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(PAGE_W, PAGE_H))
    c.setFont(font, fs + 5)
    c.drawString(
        40, PAGE_H - 50, "Quarterly report" if cfg.language == "en" else "Raport kwartalny"
    )
    for t in tables:
        _draw_table(c, t, font, fs)
    c.showPage()
    c.save()
    native_pdf = buf.getvalue()

    scale = cfg.dpi / 72.0
    page = pdfium.PdfDocument(native_pdf)[0]
    raster = page.render(scale=scale).to_pil().convert("RGB")
    img, m = _degrade(raster, cfg, rng, np_rng)
    s = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]])
    full = (np.vstack([m, [0, 0, 1]]) @ s)[:2]  # points -> degraded pixels

    gts = []
    for t in tables:
        g = _gt_for(t)
        g.bbox = _transform_box(g.bbox, full)
        g.row_boxes = [_transform_box(b, full) for b in g.row_boxes]
        g.col_boxes = [_transform_box(b, full) for b in g.col_boxes]
        for cell in g.cells:
            cell.bbox = _transform_box(cell.bbox, full)
        gts.append(g)

    pdf_bytes = native_pdf
    if cfg.scanned:
        sb = io.BytesIO()
        sc = canvas.Canvas(sb, pagesize=(PAGE_W, PAGE_H))
        sc.drawImage(ImageReader(img), 0, 0, PAGE_W, PAGE_H)
        sc.showPage()
        sc.save()
        pdf_bytes = sb.getvalue()
    return SyntheticDocument(pdf_bytes, img, float(cfg.dpi), gts,
                             {"seed": seed, "config": asdict(cfg), "scanned": cfg.scanned})  # fmt: skip


def write_document(doc: SyntheticDocument, out_dir: Path, name: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": out_dir / f"{name}.pdf",
        "png": out_dir / f"{name}.png",
        "json": out_dir / f"{name}.json",
    }
    paths["pdf"].write_bytes(doc.pdf_bytes)
    doc.image.save(paths["png"])
    paths["json"].write_text(
        json.dumps(doc.annotation(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return paths

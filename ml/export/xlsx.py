"""Excel export: merged cells, native numeric/date/currency/percent types, one sheet per table."""

from __future__ import annotations

import io
import re
from datetime import date

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from ml.export.common import sanitize_text
from ml.reconstruction.dtypes import Parsed, classify_value
from ml.types import Cell, DataType, ExtractedTable

CURRENCY_FORMATS = {
    "USD": '"$"#,##0.00', "EUR": '#,##0.00 "€"', "GBP": '"£"#,##0.00', "PLN": '#,##0.00 "zł"',
    "JPY": '"¥"#,##0', "CHF": '#,##0.00 "CHF"',
}  # fmt: skip
REVIEW_FILL = PatternFill("solid", start_color="FFF2CC")
HEADER_FILL = PatternFill("solid", start_color="E7ECF3")
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _number_format(p: Parsed) -> str:
    dec = "0" * p.decimals
    if p.dtype is DataType.PERCENTAGE:
        return "0." + "0" * max(p.decimals - 2, 0) + "%" if p.decimals > 2 else "0%"
    if p.dtype is DataType.CURRENCY:
        return CURRENCY_FORMATS.get(p.currency or "", "#,##0.00")
    if p.dtype is DataType.INTEGER:
        return "#,##0"
    return "#,##0." + dec if dec else "#,##0"


def _write_cell(ws, row: int, col: int, c: Cell, language: str | None) -> None:
    """Write one cell. Text is always stored as an explicit string so it can never be a formula."""
    text = _ILLEGAL.sub("", c.text)
    xl = ws.cell(row=row, column=col)
    p = classify_value(text, language)
    numeric = {DataType.INTEGER, DataType.DECIMAL, DataType.CURRENCY, DataType.PERCENTAGE}
    if (
        not c.is_header
        and not c.is_row_header
        and p.dtype in numeric
        and isinstance(p.value, float)
    ):
        xl.value = (
            int(p.value) if p.dtype is DataType.INTEGER and float(p.value).is_integer() else p.value
        )
        xl.number_format = _number_format(p)
        xl.alignment = Alignment(horizontal="right", vertical="center")
    elif not c.is_header and p.dtype is DataType.DATE and isinstance(p.value, date):
        xl.value = p.value
        xl.number_format = "yyyy-mm-dd"
    else:
        xl.value = sanitize_text(text)  # defence in depth: leading quote + explicit string type
        xl.data_type = "s"  # openpyxl would otherwise infer a formula from a leading '='
        xl.alignment = Alignment(vertical="center", wrap_text=True)
    if c.is_header or c.is_row_header:
        xl.font = Font(bold=True)
        xl.fill = HEADER_FILL
        xl.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if c.needs_review:
        xl.fill = REVIEW_FILL


def tables_to_xlsx(tables: list[ExtractedTable], language: str | None = None) -> bytes:
    wb = Workbook()
    index = wb.active
    index.title = "Index"
    index.append(["Sheet", "Page", "Rows", "Columns", "Detection score", "Cells needing review"])
    for c in index[1]:
        c.font = Font(bold=True)
    per_page: dict[int, int] = {}
    for t in tables:
        per_page[t.page_index] = per_page.get(t.page_index, 0) + 1
        name = f"p{t.page_index + 1}_t{per_page[t.page_index]}"  # <= 31 chars, unique
        ws = wb.create_sheet(name)
        ws["A1"] = f"Source: page {t.page_index + 1}"
        ws["A1"].data_type = "s"
        ws["A1"].font = Font(italic=True, color="666666")
        top = 3  # leave a blank row under the provenance line
        for c in t.cells:
            _write_cell(ws, top + c.row, 1 + c.col, c, language)
            if c.row_span > 1 or c.col_span > 1:
                ws.merge_cells(start_row=top + c.row, start_column=1 + c.col,
                               end_row=top + c.row + c.row_span - 1, end_column=1 + c.col + c.col_span - 1)  # fmt: skip
        if t.header_rows:
            ws.freeze_panes = ws.cell(row=top + t.header_rows, column=1)
        for col in range(1, t.n_cols + 1):
            width = max(
                (len(c.text) for c in t.cells if c.col == col - 1 and c.col_span == 1), default=8
            )
            ws.column_dimensions[get_column_letter(col)].width = min(max(width + 2, 8), 50)
        index.append(
            [
                name,
                t.page_index + 1,
                t.n_rows,
                t.n_cols,
                round(t.detection_score, 3),
                t.review_count,
            ]
        )
    for letter, width in zip("ABCDEF", (12, 8, 8, 10, 16, 20), strict=True):
        index.column_dimensions[letter].width = width
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()

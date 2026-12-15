"""Flat export formats (CSV, JSON, HTML, Markdown, Parquet) and shared helpers."""

from __future__ import annotations

import html
import io
import json
from datetime import date

import pandas as pd

from ml.reconstruction.dtypes import classify_value
from ml.types import DataType, ExtractedTable

EXPORT_FORMATS = ("xlsx", "csv", "json", "html", "md", "parquet")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def sanitize_text(value: str) -> str:
    """Neutralise spreadsheet formula injection (OWASP CSV injection guidance).

    A leading quote makes Excel/LibreOffice treat the cell as text. Genuine numbers such as
    ``-12.5`` are written as numeric cells by the XLSX exporter and never reach this function;
    for text formats a negative number keeps its sign only when it parses as a number.
    """
    if value and value.startswith(_FORMULA_PREFIXES):
        if value[0] in "+-" and classify_value(value).dtype in (
            DataType.INTEGER, DataType.DECIMAL, DataType.CURRENCY, DataType.PERCENTAGE,
        ):  # fmt: skip
            return value
        return "'" + value
    return value


def _expanded_headers(table: ExtractedTable) -> list[list[str]]:
    """Header text per header row, with spans propagated over every position they cover."""
    hr = table.header_rows
    grid = [[""] * table.n_cols for _ in range(hr)]
    for c in table.cells:
        if c.row >= hr:
            continue
        for r in range(c.row, min(c.row + c.row_span, hr)):
            for k in range(c.col, c.col + c.col_span):
                grid[r][k] = c.text
    return grid


def flatten_headers(table: ExtractedTable) -> list[str]:
    """One unique name per column; multi-level headers are joined with ' / '."""
    names: list[str] = []
    grid = _expanded_headers(table)
    for c in range(table.n_cols):
        parts: list[str] = []
        for r in range(table.header_rows):
            t = grid[r][c].strip()
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        names.append(" / ".join(parts) or f"column_{c + 1}")
    seen: dict[str, int] = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n}_{seen[n]}"
    return names


def _body_matrix(table: ExtractedTable) -> list[list[str]]:
    rows = table.to_rows()
    return rows[table.header_rows :]


def table_to_dataframe(
    table: ExtractedTable, typed: bool = False, language: str | None = None
) -> pd.DataFrame:
    """Body as a DataFrame of strings, or typed columns when every value in a column converts."""
    cols = flatten_headers(table)
    body = _body_matrix(table)
    df = pd.DataFrame(body, columns=cols) if body else pd.DataFrame(columns=cols)
    if not typed:
        return df
    for i, name in enumerate(cols):
        parsed = [classify_value(v, language) for v in df.iloc[:, i]]
        kinds = {p.dtype for p in parsed if p.dtype is not DataType.EMPTY}
        if not kinds or any(p.ambiguous for p in parsed):
            continue
        if (
            kinds <= {DataType.INTEGER, DataType.DECIMAL, DataType.CURRENCY, DataType.PERCENTAGE}
            and len(kinds - {DataType.INTEGER, DataType.DECIMAL}) <= 1
        ):
            df[name] = pd.Series(
                [p.value if p.dtype is not DataType.EMPTY else None for p in parsed],
                dtype="float64",
            )
        elif kinds == {DataType.DATE} and all(
            isinstance(p.value, date) for p in parsed if p.dtype is DataType.DATE
        ):
            df[name] = [p.value if p.dtype is DataType.DATE else None for p in parsed]
    return df


def _safe_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [sanitize_text(str(c)) for c in out.columns]
    for (
        c
    ) in out.columns:  # pandas >= 3 uses a dedicated str dtype, so never gate on dtype == object
        out[c] = out[c].map(lambda v: sanitize_text(v) if isinstance(v, str) else v)
    return out


def to_csv(table: ExtractedTable) -> bytes:
    return _safe_df(table_to_dataframe(table)).to_csv(index=False).encode("utf-8-sig")


def to_markdown(table: ExtractedTable) -> str:
    df = _safe_df(table_to_dataframe(table))
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(esc(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(esc(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def to_html(table: ExtractedTable) -> str:
    """HTML preserving spans; all text is escaped."""
    out = ["<table>"]
    for r in range(table.n_rows):
        tag_row = []
        for c in sorted((c for c in table.cells if c.row == r), key=lambda c: c.col):
            tag = "th" if c.is_header or c.is_row_header else "td"
            attrs = (f' rowspan="{c.row_span}"' if c.row_span > 1 else "") + (
                f' colspan="{c.col_span}"' if c.col_span > 1 else ""
            )
            tag_row.append(f"<{tag}{attrs}>{html.escape(c.text)}</{tag}>")
        out.append("  <tr>" + "".join(tag_row) + "</tr>")
    out.append("</table>")
    return "\n".join(out) + "\n"


def to_json(tables: list[ExtractedTable]) -> str:
    def cell(c):
        return {
            "row": c.row, "col": c.col, "row_span": c.row_span, "col_span": c.col_span,
            "text": c.text, "is_header": c.is_header, "data_type": c.data_type.value,
            "confidence": round(c.confidence, 4), "needs_review": c.needs_review,
            "review_reasons": c.review_reasons, "bbox": [round(v, 1) for v in c.bbox.to_list()],
        }  # fmt: skip

    return json.dumps(
        {"tables": [{
            "page": t.page_index + 1, "bbox": [round(v, 1) for v in t.bbox.to_list()],
            "detection_score": round(t.detection_score, 4), "n_rows": t.n_rows, "n_cols": t.n_cols,
            "header_rows": t.header_rows, "column_types": [x.value for x in t.column_types],
            "warnings": t.warnings, "cells": [cell(c) for c in t.cells],
        } for t in tables]},
        ensure_ascii=False, indent=2,
    )  # fmt: skip


def to_parquet(table: ExtractedTable, language: str | None = None) -> bytes:
    buf = io.BytesIO()
    table_to_dataframe(table, typed=True, language=language).to_parquet(
        buf, index=False, engine="pyarrow"
    )
    return buf.getvalue()


def export_tables(
    tables: list[ExtractedTable], fmt: str, language: str | None = None
) -> tuple[bytes, str, str]:
    """Return ``(payload, media_type, file_extension)``.

    Single-table formats (CSV / Markdown / HTML / Parquet) export the first table when one is
    given; multiple tables are concatenated for Markdown/HTML and rejected for CSV/Parquet so that
    nothing is silently dropped.
    """
    from ml.export.xlsx import tables_to_xlsx

    if fmt not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format '{fmt}'. Choose one of {EXPORT_FORMATS}")
    if fmt == "xlsx":
        return (tables_to_xlsx(tables, language),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx")  # fmt: skip
    if fmt == "json":
        return to_json(tables).encode("utf-8"), "application/json", "json"
    if fmt == "md":
        return "\n".join(to_markdown(t) for t in tables).encode("utf-8"), "text/markdown", "md"
    if fmt == "html":
        return "\n".join(to_html(t) for t in tables).encode("utf-8"), "text/html", "html"
    if len(tables) != 1:
        raise ValueError(
            f"'{fmt}' exports exactly one table; got {len(tables)}. Select one or use xlsx/json."
        )
    if fmt == "csv":
        return to_csv(tables[0]), "text/csv", "csv"
    return to_parquet(tables[0], language), "application/vnd.apache.parquet", "parquet"

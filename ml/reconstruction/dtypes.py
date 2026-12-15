"""Value classification (number / currency / percentage / date / text) for EN and PL tables.

Ambiguity is reported, never resolved silently: ``03/04/2024`` yields ``DATE`` with
``value=None, ambiguous=True`` so the cell is flagged for manual review.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from ml.types import Cell, DataType, ExtractedTable

CURRENCIES = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "zł": "PLN", "pln": "PLN", "usd": "USD",
              "eur": "EUR", "gbp": "GBP", "chf": "CHF"}  # fmt: skip
_CUR_RE = r"(?:\$|€|£|¥|zł|PLN|USD|EUR|GBP|CHF)"
_NUM_CHARS = r"[\d\s  .,'’]"
_SPACES = "   "

MONTHS = {
    # English
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
    "oct": 10, "nov": 11, "dec": 12,
    # Polish (nominative + genitive, as used in dates)
    "styczeń": 1, "stycznia": 1, "luty": 2, "lutego": 2, "marzec": 3, "marca": 3, "kwiecień": 4,
    "kwietnia": 4, "maj": 5, "maja": 5, "czerwiec": 6, "czerwca": 6, "lipiec": 7, "lipca": 7,
    "sierpień": 8, "sierpnia": 8, "wrzesień": 9, "września": 9, "październik": 10,
    "października": 10, "listopad": 11, "listopada": 11, "grudzień": 12, "grudnia": 12,
    "sty": 1, "lut": 2, "kwi": 4, "cze": 6, "lip": 7, "sie": 8, "wrz": 9, "paź": 10, "lis": 11, "gru": 12,
}  # fmt: skip


@dataclass(slots=True)
class Parsed:
    dtype: DataType
    value: float | date | str | None
    currency: str | None = None
    ambiguous: bool = False
    decimals: int = 0


def parse_number(s: str, decimal_hint: str | None = None) -> tuple[float, int] | None:
    """Parse '1 234,56', '1,234.56', '(12.5)', '-3', '12-' ... -> (value, n_decimals)."""
    t = s.strip().replace("−", "-").replace("–", "-")
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1].strip()
    if t.endswith("-"):
        neg, t = True, t[:-1].strip()
    if t.startswith("-"):
        neg, t = True, t[1:].strip()
    elif t.startswith("+"):
        t = t[1:].strip()
    if not t or not re.fullmatch(_NUM_CHARS + "+", t) or not t[0].isdigit() or not t[-1].isdigit():
        return None
    t = re.sub(r"[  '’]", " ", t)
    if " " in t:  # space = thousands separator only if groups of exactly 3 follow
        if not re.fullmatch(r"\d{1,3}( \d{3})+([.,]\d+)?", t):
            return None
        t = t.replace(" ", "")
    dot, comma = t.count("."), t.count(",")
    if dot and comma:
        dec = "." if t.rfind(".") > t.rfind(",") else ","
    elif dot or comma:
        sep = "." if dot else ","
        n = dot or comma
        grouped = re.fullmatch(r"\d{1,3}(" + re.escape(sep) + r"\d{3})+", t) is not None
        if n > 1 and not grouped:
            return None
        if n > 1 or (grouped and decimal_hint is None):
            dec = "," if sep == "." else "."  # sep is a thousands separator
        elif grouped:  # single separator + exactly 3 digits: use language hint
            dec = decimal_hint or sep
        else:
            dec = sep
    else:
        dec = "."
    thousands = "," if dec == "." else "."
    clean = t.replace(thousands, "")
    if clean.count(dec) > 1:
        return None
    clean = clean.replace(dec, ".")
    try:
        v = float(clean)
    except ValueError:
        return None
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    return (-v if neg else v), decimals


def _parse_date(s: str) -> Parsed | None:
    t = s.strip().rstrip(".")
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
    if m:
        return _mk(int(m[1]), int(m[2]), int(m[3]), s)
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", t)  # dotted => day-first (PL/DE)
    if m:
        return _mk(int(m[3]), int(m[2]), int(m[1]), s)
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", t)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        if a > 12 >= b:
            return _mk(y, b, a, s)
        if b > 12 >= a:
            return _mk(y, a, b, s)
        if a == b:
            return _mk(y, a, b, s)
        return Parsed(DataType.DATE, None, ambiguous=True)
    low = t.lower().replace(",", "")
    m = re.fullmatch(r"(\d{1,2})\s+([^\W\d_]+)\s+(\d{4})", low)
    if m and m[2] in MONTHS:
        return _mk(int(m[3]), MONTHS[m[2]], int(m[1]), s)
    m = re.fullmatch(r"([^\W\d_]+)\s+(\d{1,2})\s+(\d{4})", low)
    if m and m[1] in MONTHS:
        return _mk(int(m[3]), MONTHS[m[1]], int(m[2]), s)
    return None


def _mk(y: int, mo: int, d: int, _raw: str) -> Parsed | None:
    try:
        return Parsed(DataType.DATE, date(y, mo, d))
    except ValueError:
        return None


def classify_value(text: str, language: str | None = None) -> Parsed:
    t = (text or "").strip()
    if not t:
        return Parsed(DataType.EMPTY, None)
    hint = "," if language == "pl" else ("." if language == "en" else None)

    if (d := _parse_date(t)) is not None:
        return d

    m = re.fullmatch(r"(.+?)\s*%", t)
    if m and (n := parse_number(m[1], hint)) is not None:
        return Parsed(DataType.PERCENTAGE, n[0] / 100.0, decimals=n[1] + 2)

    for pat in (rf"({_CUR_RE})\s*(.+)", rf"(.+?)\s*({_CUR_RE})"):
        m = re.fullmatch(pat, t, flags=re.IGNORECASE)
        if m:
            cur, num = (
                (m[1], m[2]) if re.fullmatch(_CUR_RE, m[1], flags=re.IGNORECASE) else (m[2], m[1])
            )
            sign = ""
            if num.startswith(("-", "−")):
                sign, num = "-", num[1:].strip()
            n = parse_number(sign + num, hint)
            if n is not None:
                return Parsed(
                    DataType.CURRENCY, n[0], CURRENCIES.get(cur.lower(), cur), decimals=n[1]
                )

    n = parse_number(t, hint)
    if n is not None:
        if re.fullmatch(r"0\d+", t):  # identifiers with leading zeros stay text
            return Parsed(DataType.TEXT, t)
        return Parsed(DataType.INTEGER if n[1] == 0 else DataType.DECIMAL, n[0], decimals=n[1])
    return Parsed(DataType.TEXT, t)


_NUMERIC_GROUP = {DataType.INTEGER, DataType.DECIMAL}


def _group(t: DataType) -> DataType:
    return DataType.DECIMAL if t in _NUMERIC_GROUP else t


def annotate_types(
    table: ExtractedTable, language: str | None = None, min_share: float = 0.8
) -> list[DataType]:
    """Set ``data_type`` / ``value`` on every cell; flag cells that break their column's type.

    Returns the inferred type for each column (``TEXT`` when no type dominates).
    """
    for c in table.cells:
        p = classify_value(c.text, language)
        c.data_type, c.value = p.dtype, p.value
        if p.ambiguous:
            _flag(c, "ambiguous date format (day/month order unknown)")
    col_types: list[DataType] = []
    for col in range(table.n_cols):
        body = [
            c for c in table.cells
            if c.col == col and c.col_span == 1 and not c.is_header and not c.is_row_header
            and c.data_type is not DataType.EMPTY
        ]  # fmt: skip
        if not body:
            col_types.append(DataType.TEXT)
            continue
        counts = Counter(_group(c.data_type) for c in body)
        top, n = counts.most_common(1)[0]
        if top is DataType.TEXT or n / len(body) < min_share:
            col_types.append(DataType.TEXT)
            continue
        members = [c for c in body if _group(c.data_type) is top]
        all_int = top is DataType.DECIMAL and all(c.data_type is DataType.INTEGER for c in members)
        col_types.append(DataType.INTEGER if all_int else top)
        for c in body:
            if _group(c.data_type) is not top:
                _flag(c, f"value does not match column type '{top.value}'")
    return col_types


def _flag(c: Cell, reason: str) -> None:
    c.needs_review = True
    if reason not in c.review_reasons:
        c.review_reasons.append(reason)

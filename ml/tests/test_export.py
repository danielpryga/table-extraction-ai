import io
import json
from datetime import date

import pandas as pd
import pytest
from openpyxl import load_workbook

from ml.export import EXPORT_FORMATS, export_tables, flatten_headers, sanitize_text, tables_to_xlsx
from ml.reconstruction import annotate_types
from ml.tests.helpers import make_table

ROWS = [
    ["Region", "Q1", "", "Date"],
    ["", "Revenue", "Margin", ""],
    ["North", "$1,200.50", "12.5%", "2024-03-15"],
    ["South", "$980.00", "9.0%", "2024-04-01"],
]
SPANS = {(0, 1): (1, 2), (0, 0): (2, 1), (0, 3): (2, 1)}


@pytest.fixture
def table():
    t = make_table(ROWS, header_rows=2, spans=SPANS)
    t.column_types = annotate_types(t, "en")
    return t


def _wb(table):
    return load_workbook(io.BytesIO(tables_to_xlsx([table], "en")))


def test_xlsx_preserves_merges_and_provenance(table):
    wb = _wb(table)
    assert wb.sheetnames == ["Index", "p1_t1"]
    ws = wb["p1_t1"]
    assert {str(r) for r in ws.merged_cells.ranges} == {"B3:C3", "A3:A4", "D3:D4"}
    assert ws["A1"].value == "Source: page 1"
    assert ws["A3"].value == "Region" and ws["A3"].font.bold
    assert ws.freeze_panes == "A5"
    idx = wb["Index"]
    assert [c.value for c in idx[2]][:4] == ["p1_t1", 1, 4, 4]


def test_xlsx_native_types_and_formats(table):
    ws = _wb(table)["p1_t1"]
    amount, pct, dt = ws["B5"], ws["C5"], ws["D5"]
    assert amount.value == pytest.approx(1200.5) and amount.number_format == '"$"#,##0.00'
    assert pct.value == pytest.approx(0.125) and pct.number_format.endswith("%")
    assert dt.value.date() == date(2024, 3, 15) and dt.number_format == "yyyy-mm-dd"
    assert ws["A5"].value == "North" and ws["A5"].data_type == "s"


def test_xlsx_multiple_tables_become_separate_sheets_with_page_refs():
    a = make_table([["h"], ["1"]])
    b = make_table([["h"], ["2"]])
    b.page_index = 2
    wb = load_workbook(io.BytesIO(tables_to_xlsx([a, b, a])))
    assert wb.sheetnames == ["Index", "p1_t1", "p3_t1", "p1_t2"]
    assert wb["p3_t1"]["A1"].value == "Source: page 3"


def test_xlsx_marks_review_cells():
    t = make_table([["h"], ["x"]])
    t.cells[1].needs_review = True
    ws = load_workbook(io.BytesIO(tables_to_xlsx([t])))["p1_t1"]
    assert ws["A4"].fill.start_color.rgb.endswith("FFF2CC")


PAYLOADS = [
    "=1+1",
    '=HYPERLINK("http://evil","x")',
    "+SUM(A1)",
    "@SUM(A1)",
    "-2+3",
    "\t=1",
    "=cmd|' /C calc'!A0",
]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_xlsx_formula_injection_neutralised(payload):
    t = make_table([["h", "h2"], [payload, "ok"]])
    ws = load_workbook(io.BytesIO(tables_to_xlsx([t])))["p1_t1"]
    cell = ws["A4"]
    assert cell.data_type != "f"
    assert not str(cell.value).lstrip().startswith(("=", "+", "@")) and not str(
        cell.value
    ).startswith("-")


@pytest.mark.parametrize("payload", PAYLOADS)
def test_csv_formula_injection_neutralised(payload):
    t = make_table([["h"], [payload]])
    data = export_tables([t], "csv")[0].decode("utf-8-sig")
    value = data.splitlines()[1].strip('"')
    assert not value.startswith(("=", "+", "@", "-", "\t"))


def test_sanitize_keeps_genuine_negative_numbers():
    assert sanitize_text("-12.50") == "-12.50"
    assert sanitize_text("-abc") == "'-abc"
    assert sanitize_text("plain") == "plain"


def test_flatten_headers_multilevel_and_unique(table):
    assert flatten_headers(table) == ["Region", "Q1 / Revenue", "Q1 / Margin", "Date"]
    dup = make_table([["a", "a"], ["1", "2"]])
    assert flatten_headers(dup) == ["a", "a_2"]
    nohdr = make_table([["1", "2"]], header_rows=0)
    assert flatten_headers(nohdr) == ["column_1", "column_2"]


def test_csv_json_markdown_html_roundtrip(table):
    csv, mt, ext = export_tables([table], "csv", "en")
    df = pd.read_csv(io.BytesIO(csv))
    assert (
        list(df.columns)[0] == "Region" and df.shape == (2, 4) and (mt, ext) == ("text/csv", "csv")
    )
    js = json.loads(export_tables([table], "json")[0])
    t0 = js["tables"][0]
    assert t0["page"] == 1 and len(t0["cells"]) == len(table.cells)
    assert any(c["col_span"] == 2 for c in t0["cells"])
    md = export_tables([table], "md")[0].decode()
    assert md.splitlines()[0].startswith("| Region |") and "North" in md
    html = export_tables([table], "html")[0].decode()
    assert 'colspan="2"' in html and 'rowspan="2"' in html


def test_html_escapes_markup():
    t = make_table([["h"], ["<script>alert(1)</script>"]])
    out = export_tables([t], "html")[0].decode()
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_parquet_has_typed_columns(table):
    payload, _, ext = export_tables([table], "parquet", "en")
    df = pd.read_parquet(io.BytesIO(payload))
    assert ext == "parquet"
    assert df["Q1 / Revenue"].dtype == "float64" and df["Q1 / Revenue"].tolist() == [1200.5, 980.0]
    assert df["Date"].tolist() == [date(2024, 3, 15), date(2024, 4, 1)]


def test_parquet_keeps_strings_when_column_is_mixed():
    t = make_table([["v"], ["1"], ["n/a"]])
    df = pd.read_parquet(io.BytesIO(export_tables([t], "parquet")[0]))
    assert df["v"].tolist() == ["1", "n/a"]


def test_single_table_formats_refuse_multiple_tables_instead_of_dropping():
    t = make_table([["h"], ["1"]])
    for fmt in ("csv", "parquet"):
        with pytest.raises(ValueError, match="exactly one table"):
            export_tables([t, t], fmt)


def test_unknown_format_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        export_tables([make_table([["h"], ["1"]])], "pdf")
    assert set(EXPORT_FORMATS) == {"xlsx", "csv", "json", "html", "md", "parquet"}

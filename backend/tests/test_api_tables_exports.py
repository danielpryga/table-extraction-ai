"""Editing with audit trail, concurrency control and exports through the API."""

import io

import pandas as pd
import pytest
from openpyxl import load_workbook

API = "/api/v1"


@pytest.fixture
def table(client, processed):
    doc_id, _ = processed
    t = client.get(f"{API}/documents/{doc_id}/tables").json()[0]
    return client.get(f"{API}/tables/{t['id']}").json()


def plain(t, col, skip=0):
    """First body cell (no spans) in a column; fixtures contain row spans so fixed coordinates are unsafe."""
    body = [
        c
        for c in t["cells"]
        if c["row"] >= t["header_rows"]
        and c["col"] == col
        and c["row_span"] == 1
        and c["col_span"] == 1
    ]
    return body[skip]


def _update_payload(t, **over):
    p = {"n_rows": t["n_rows"], "n_cols": t["n_cols"], "header_rows": t["header_rows"], "expected_version": t["version"],
         "cells": [{"id": c["id"], "row": c["row"], "col": c["col"], "row_span": c["row_span"], "col_span": c["col_span"],
                    "text": c["text"], "bbox": c["bbox"]} for c in t["cells"]]}  # fmt: skip
    p.update(over)
    return p


def test_patch_cell_records_correction_and_keeps_original(client, table):
    body_cell = plain(table, 1)
    r = client.patch(
        f"{API}/tables/{table['id']}/cells/{body_cell['id']}", json={"text": "Corrected"}
    )
    assert r.status_code == 200
    out = r.json()
    assert out["text"] == "Corrected" and out["original_text"] == body_cell["text"], (
        "original must stay comparable"
    )
    log = client.get(f"{API}/tables/{table['id']}/corrections").json()
    assert log[0]["action"] == "cell_edit" and log[0]["detail"]["after"] == "Corrected"
    refreshed = client.get(f"{API}/tables/{table['id']}").json()
    assert refreshed["corrected"] is True and refreshed["version"] == table["version"] + 1


def test_editing_updates_data_type(client, table):
    cell = plain(table, 1)
    out = client.patch(
        f"{API}/tables/{table['id']}/cells/{cell['id']}", json={"text": "12,5%"}
    ).json()
    assert out["data_type"] == "percentage"


def test_editing_clears_review_flag(client, table):
    cell = plain(table, 1)
    url = f"{API}/tables/{table['id']}/cells/{cell['id']}"
    client.patch(url, json={"needs_review": True})

    def get():
        cells = client.get(f"{API}/tables/{table['id']}").json()["cells"]
        return next(c for c in cells if c["id"] == cell["id"])

    assert get()["needs_review"] is True
    client.patch(url, json={"text": "fixed"})
    assert get()["needs_review"] is False


def test_put_adds_row_and_logs_structure_edit(client, table):
    p = _update_payload(table, n_rows=table["n_rows"] + 1)
    p["cells"].extend(
        {"row": table["n_rows"], "col": c, "text": f"new{c}"} for c in range(table["n_cols"])
    )
    r = client.put(f"{API}/tables/{table['id']}", json=p)
    assert r.status_code == 200 and r.json()["n_rows"] == table["n_rows"] + 1
    last = [c for c in r.json()["cells"] if c["row"] == table["n_rows"]]
    assert [c["text"] for c in last] == [f"new{i}" for i in range(table["n_cols"])]
    assert all(c["original_text"] == "" for c in last)
    log = client.get(f"{API}/tables/{table['id']}/corrections").json()
    assert (
        log[0]["action"] == "structure_edit"
        and log[0]["detail"]["shape_after"][0] == table["n_rows"] + 1
    )


@pytest.mark.parametrize("mutate", ["overlap", "gap", "out_of_bounds"])
def test_put_rejects_invalid_grids(client, table, mutate):
    p = _update_payload(table)
    if mutate == "overlap":
        p["cells"].append({"row": 3, "col": 0, "text": "dup"})
    elif mutate == "gap":
        p["cells"].pop()
    else:
        p["cells"][-1]["row_span"] = 99
    r = client.put(f"{API}/tables/{table['id']}", json=p)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_table"
    assert client.get(f"{API}/tables/{table['id']}").json()["version"] == table["version"], (
        "no partial writes"
    )


def test_stale_version_conflicts(client, table):
    cell = plain(table, 1)
    client.patch(f"{API}/tables/{table['id']}/cells/{cell['id']}", json={"text": "x"})
    r = client.put(f"{API}/tables/{table['id']}", json=_update_payload(table))
    assert r.status_code == 409 and r.json()["error"]["code"] == "version_conflict"


def test_merge_via_put_and_split_roundtrip(client, table):
    row = next(
        c["row"]
        for c in table["cells"]
        if c["row"] >= table["header_rows"]
        and c["col"] == 1
        and c["row_span"] == 1
        and any(
            d["row"] == c["row"] and d["col"] == 2 and d["row_span"] == 1 for d in table["cells"]
        )
    )
    cells = [
        c for c in _update_payload(table)["cells"] if not (c["row"] == row and c["col"] in (1, 2))
    ]
    cells.append({"row": row, "col": 1, "col_span": 2, "text": "merged"})
    r = client.put(f"{API}/tables/{table['id']}", json=_update_payload(table, cells=cells))
    assert r.status_code == 200
    assert any(c["col_span"] == 2 and c["text"] == "merged" for c in r.json()["cells"])


def test_export_xlsx_has_corrections_merges_and_page_refs(client, processed, table):
    doc_id, _ = processed
    cell = plain(table, 1)
    client.patch(
        f"{API}/tables/{table['id']}/cells/{cell['id']}", json={"text": '=HYPERLINK("http://evil")'}
    )
    r = client.post(f"{API}/documents/{doc_id}/exports", json={"format": "xlsx", "language": "pl"})
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    wb = load_workbook(io.BytesIO(r.content))
    ws = wb["p1_t1"]
    assert ws["A1"].value == "Source: page 1" and ws.merged_cells.ranges
    target = ws.cell(row=3 + cell["row"], column=1 + cell["col"])
    assert target.data_type != "f" and str(target.value).startswith("'="), (
        "injection must be neutralised"
    )


@pytest.mark.parametrize(("fmt", "check"), [
    ("csv", lambda b: len(pd.read_csv(io.BytesIO(b))) > 3),
    ("json", lambda b: b'"tables"' in b),
    ("html", lambda b: b"<table>" in b),
    ("md", lambda b: b.startswith(b"|")),
    ("parquet", lambda b: len(pd.read_parquet(io.BytesIO(b))) > 3),
])  # fmt: skip
def test_export_formats(client, processed, fmt, check):
    doc_id, _ = processed
    r = client.post(f"{API}/documents/{doc_id}/exports", json={"format": fmt})
    assert r.status_code == 200 and check(r.content)


def test_export_history_and_download(client, processed):
    doc_id, _ = processed
    client.post(f"{API}/documents/{doc_id}/exports", json={"format": "csv"})
    hist = client.get(f"{API}/exports?document_id={doc_id}").json()["items"]
    assert len(hist) == 1 and hist[0]["format"] == "csv" and hist[0]["size_bytes"] > 0
    dl = client.get(f"{API}/exports/{hist[0]['id']}/download")
    assert dl.status_code == 200 and dl.content.startswith(b"\xef\xbb\xbf")


def test_export_errors(client, processed, fake_models, doc_en):
    doc_id, _ = processed
    assert (
        client.post(f"{API}/documents/{doc_id}/exports", json={"format": "pdf"}).status_code == 422
    )
    r = client.post(
        f"{API}/documents/{doc_id}/exports", json={"format": "csv", "table_ids": ["nope"]}
    )
    assert r.status_code == 404
    assert client.get(f"{API}/exports/nope/download").status_code == 404

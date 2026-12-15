"""Validate an exported workbook: opens with openpyxl, has data, contains expected text, no live formulas.

    python scripts/validate_xlsx.py frontend/test-results/export.xlsx --expect E2E-EDIT
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from openpyxl import load_workbook


def validate(path: Path, expect: list[str]) -> list[str]:
    problems: list[str] = []
    if not zipfile.is_zipfile(path):
        return [f"{path} is not a zip/XLSX container"]
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            problems.append(f"corrupt member {bad}")
        if "xl/workbook.xml" not in z.namelist():
            problems.append("missing xl/workbook.xml")
    wb = load_workbook(path)  # data_only=False: formulas stay visible
    values: list[str] = []
    for ws in wb.worksheets:
        if ws.max_row < 2 or ws.max_column < 2:
            problems.append(f"sheet {ws.title!r} is smaller than 2x2")
        for row in ws.iter_rows():
            for c in row:
                if c.value is None:
                    continue
                if c.data_type == "f":
                    problems.append(f"{ws.title}!{c.coordinate} is a live formula: {c.value!r}")
                values.append(str(c.value))
    blob = "\n".join(values)
    problems += [f"expected text {e!r} not found" for e in expect if e not in blob]
    print(f"{path.name}: {len(wb.worksheets)} sheet(s), {len(values)} non-empty cells")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--expect", action="append", default=[])
    a = ap.parse_args()
    problems = validate(a.xlsx, a.expect)
    for p in problems:
        print("FAIL:", p, file=sys.stderr)
    print("OK" if not problems else "INVALID")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

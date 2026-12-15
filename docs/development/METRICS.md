# Metric verification

`ml/evaluation/metrics.py` implements TEDS and GriTS. Both were compared with the original code.

| Metric | Reference (pinned) | Result |
|---|---|---|
| TEDS | ibm-aur-nlp/PubTabNet `src/metric.py` @ `8ffde90` (APTED + normalised Levenshtein) | matches to 1e-9 on 29 cases |
| GriTS Top / Con / Loc | microsoft/table-transformer `src/grits.py` @ `16d124f` (MIT) | matches to 1e-9 on 29 cases |

Reference values live in `ml/tests/fixtures/metric_reference.json`; regenerate with
`python scripts/generate_metric_fixtures.py` (downloads the pinned reference files, needs `apted`, `lxml`,
`distance`, `tqdm`). The reference code is not vendored. The regression test is
`ml/tests/test_metrics_reference.py`. The 29 cases are hand-written (identical, merged header, row span,
merge vs plain, single cell) plus 24 seeded random tables, each with one mutation (text change, blanked
cell, shifted boxes, extra row, split spans).

## What was wrong before

* GriTS used an alternating 1-D alignment heuristic with exact-match (Top) and edit-distance (Con)
  rewards. The reference uses the factored 2D-MSS (rows and columns aligned independently), IoU over
  relative-span boxes (Top) and LCS similarity (Con). Replaced by a port.
* TEDS counted the `table` root node in the denominator. The reference counts descendants only, so the old
  score was slightly inflated. Fixed.
* Effect on the synthetic benchmark (30 documents): TEDS 0.870 -> 0.863, GriTS-Top 0.893 -> 0.917,
  GriTS-Con 0.899 -> 0.905. The structure experiment was re-run; `RESULTS.md` holds the new numbers.

## Remaining differences (deliberate)

* **Empty tables.** The reference TEDS returns 0 when neither side contains a table; here two empty tables
  score 1.0.
* **Uncovered grid positions.** The reference raises on predictions with holes in the grid. Here a hole
  gets zero reward, so malformed predictions get a score in [0, 1].
* **IoU union.** GriTS_Top/Loc reward is intersection over the *enclosing rectangle* (PyMuPDF
  `include_rect`), not the area union. Ported as is, so scores are not standard IoU.
* **Rect.** PyMuPDF `fitz.Rect` (AGPL) is replaced by a numpy rectangle; verified identical on the fixtures.
* **Text normalisation.** Cell text is whitespace-collapsed before comparison (the reference compares raw
  strings; its datasets are already tokenised).
* **TEDS tree distance** is an own Zhang-Shasha implementation (APTED is not a runtime dependency); it is
  tested against APTED through the fixtures.
* Only GriTS F-score is exposed; the reference's precision, recall and upper bound are computed internally.
* The structure-only TEDS variant is not exposed (fixtures record it for reference only).

Published GriTS/TEDS numbers use other datasets and OCR inputs, so compare only like with like.

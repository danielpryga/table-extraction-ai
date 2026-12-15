# Dataset card: synthetic table documents

## What it is

A deterministic generator (`ml/datasets/synthetic.py`) that renders single-page PDFs with one or more tables
and writes **exact ground truth**: table boxes, row/column boxes, every cell (text, span, bbox, header flag) and header depth.
It is the only dataset behind the measured numbers in this repository. It contains no real or personal data.

## Variation

Languages (English, Polish with diacritics and decimal commas), border style (full, horizontal rules only, none), single and
two-level headers with spans, row-group labels, fonts (sans, serif, mono), table size, and optional degradation for scans
(rotation, blur, noise, JPEG compression, DPI). Cell contents include text, integers, decimals, percentages, currency and dates.

## Splits and leakage

Splits are **document-level and seed-based** (`ml/datasets/splits.py`): train 1000-1999, validation 2000-2199, test 2200-2399
(`dataset_info` in `ml/evaluation/runner.py`). Ranges are disjoint by construction and checked by `assert_no_leakage`; training
asserts it before starting. Benchmarks use only test seeds.

## Limitations

Synthetic tables are cleaner and more regular than real ones: no stamps, handwriting, skewed multi-column
layouts, multi-page tables or unusual typography. Results on this data are an upper bound for real-world behaviour, not an estimate of it.
The scanned variants are rendered from PDFs and degraded in software, which is not the same as optical scanning.

## Real datasets (not used for any reported result)

`scripts/download_datasets.py` can fetch PubTables-1M and FinTabNet.c from Hugging Face (CDLA-Permissive-2.0, commits pinned; use
`--dry-run` to see sizes first). No script converts them to the training format yet; see `ROADMAP.md`. ICDAR competition data
requires registration with the organisers and cannot be fetched automatically.

## Example documents

`examples/` holds nine generated documents (PDF, PNG, ground-truth JSON, expected CSV of the first table) made by `scripts/generate_examples.py`.

# Dataset card: synthetic table documents

## What it is

A deterministic generator (`ml/datasets/synthetic.py`) that renders single-page PDFs with one or more tables
and writes **exact ground truth**: table boxes, row/column boxes, every cell (text, span, bbox, header flag) and header depth.
It is the dataset behind the synthetic measurements and contains no real or personal data. A second, real dataset subset is used for the real-data results (below).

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

## Real data: PubTables-1M validation subset (used for the real-data results)

`scripts/download_datasets.py fetch pubtables1m-structure-val` downloads the structure validation archives of `bsmock/pubtables-1m`
(commit `35b1c09`, CDLA-Permissive-2.0, 6.5 GB, git-ignored). `scripts/prepare_pubtables_subset.py --n 300 --seed 20261215` samples 300 of 94,959 tables
and keeps the original table ids; `benchmarks/run_real_benchmark.py` derives ground-truth cells from the Pascal VOC annotations and the word boxes
with this project's reconstruction code (not the official canonical cell list). Tables are scientific-article tables from PubMed Central, so
the domain is narrow. The pretrained Table Transformer was trained on PubTables-1M: no independent-generalisation claim is made.
FinTabNet.c and the ICDAR competition data (registration required) were not used. No conversion to the fine-tuning format exists yet; see `ROADMAP.md`.

## Example documents

`examples/` holds nine generated documents (PDF, PNG, ground-truth JSON, expected CSV of the first table) made by `scripts/generate_examples.py`.

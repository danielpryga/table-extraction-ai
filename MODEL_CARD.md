# Model card: Table Extraction AI pipeline

This card describes the **pipeline** and the third-party models it runs. This repository contains
**no weights of its own**: the default configuration uses pre-trained checkpoints downloaded on first use.
Fine-tuning scripts exist (`ml/training`) but no fine-tuned model has been trained or published here, so there are no
fine-tuned results to report.

## Components

| Stage | Default | Alternatives | Licence |
|---|---|---|---|
| Table detection | `microsoft/table-transformer-detection` (DETR, ~29M parameters) | classical OpenCV ruling-line detector | MIT |
| Structure recognition | `microsoft/table-transformer-structure-recognition-v1.1-all` | none | MIT |
| Text | native PDF text layer when present | Tesseract, PaddleOCR (`pl`, `en`) | Apache-2.0 |
| Reconstruction | own code: grid from row/column/spanning boxes, word-to-cell assignment, type inference | | MIT |

Revisions are pinned in `ml/models/tatr.py`.

## Intended use

Extracting tables from business documents, reports and papers into editable data, **with a human
reviewing cells that the system flags**. It is a decision-support tool, not an unattended data feed.

## Measured performance (synthetic data only)

All numbers below are from `benchmarks/results/synthetic-benchmark.json` (rendered in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)), measured 2026-12-15 on an AMD Ryzen 7 5700G, 16 threads, CPU only,
torch 2.15, transformers 5.27. Test documents come from seed range 2200-2399, disjoint from any training seeds.

| Task | Result |
|---|---|
| Table detection (30 docs, IoU 0.5) | Table Transformer: P 1.00 / R 1.00, mAP@.5:.95 0.856, median 0.37 s per page. Classical OpenCV: P 1.00 / R 0.33 (finds only fully ruled tables), 0.05 s |
| Structure (30 docs, native text) | TEDS 0.863, GriTS-Top 0.917, GriTS-Con 0.905, cell accuracy 0.711, exact-table 0.433 |
| Structure by borders | TEDS 0.930 (full), 0.841 (horizontal), 0.817 (none); cell accuracy 0.874 / 0.756 / 0.503 |
| OCR (8 scanned docs, oracle structure) | PaddleOCR: CER 0.010, cell exact match 0.923, ~13 s per document on CPU. Tesseract: **not measured** (binary absent on the benchmark machine) |
| Preprocessing (8 rotated, noisy scans) | cell exact match 0.559 without preprocessing vs 0.739 with deskew; CER 0.417 vs 0.211 |

TEDS and GriTS (`ml/evaluation/metrics.py`) are checked against the original reference code on 29
reference-computed cases (`ml/tests/test_metrics_reference.py`, agreement to 1e-9); remaining
differences are listed in [docs/development/METRICS.md](docs/development/METRICS.md). The sample sizes are small (8 to 30 documents): treat differences of a few points as noise.

## Limitations and failure modes (observed)

- **Synthetic scores do not predict real-world scores** (in either direction). Real scans, stamps, multi-page tables, merged
  cells in the wild, and unusual layouts are not represented in the measurements. Detection scoring 1.0
  here says little about real documents.
- **Borderless tables were the weak spot on synthetic data** (40% right shape, 50% right header rows), but this did not
  reproduce on the 300-table PubTables-1M subset (TEDS 0.981 for tables without ruling lines). The model was trained on that corpus,
  so the real-data scores are in-distribution; see `benchmarks/RESULTS.md`.
- **Diacritics can be dropped with high confidence**: in a manual run PaddleOCR read `Wrocław` as `Wroclaw` at confidence 0.94-0.97, so
  confidence alone cannot be trusted to find every error. In the benchmark, mean confidence of wrong cells was still 0.968.
- Page orientation: 90-degree rotations are detected; 180-degree flips are not. Tables that are rotated
  individually inside an upright page are not handled.
- Tesseract output on low-quality scans contains stray characters (for example a leading quote in a header cell in `docs/screenshots/07-ocr-confidence.png`).
- No GPU path was exercised (the developer machine has an AMD GPU without CUDA). CPU is the only tested device;
  CUDA is supported by the code through PyTorch but untested here; ROCm/DirectML are **not** claimed.
- PaddleOCR is slow on CPU (~13 s per small document) and its dependencies conflict with OpenCV builds, so it is an optional extra.

## Ethical and privacy notes

Documents are processed locally and are never sent to a third party. Extracted tables can contain personal or
financial data: protect the storage volume and database accordingly. Model weights come from Hugging Face on first run.

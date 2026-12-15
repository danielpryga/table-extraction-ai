# Roadmap

Honest list of what is missing. Items are not promises.

## Next
- **Real-data evaluation.** Converter from PubTables-1M / FinTabNet.c into the training and benchmark format, then publish results with the
  same harness. Until then every claim is "on synthetic data".
- **A real fine-tuning run** with logged curves (the pipeline and smoke test exist, but only a 2-epoch smoke run has been executed; no model was trained to convergence).
- **Authentication and multi-user support** (currently trusted-network only).
- **Tesseract numbers** in the OCR benchmark (needs the binary on the benchmark machine; CI's ML workflow installs it).
- **Orientation 180 degrees** and per-table rotation handling.
- **Multi-page and cross-page tables.**

## Later
- Faster OCR path for scans (batching, lighter PaddleOCR models) and a GPU-tested Docker image.
- ROCm / DirectML verification on AMD hardware, documented only after it has been run.
- Cell-level learned confidence calibration (confidence currently misses dropped diacritics).
- Table-to-formula export (computed totals), and per-document-type post-processing rules.
- Bundle splitting in the frontend (the production build is a single ~1.4 MB chunk, mostly PDF.js).

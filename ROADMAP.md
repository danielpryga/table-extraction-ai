# Roadmap

Honest list of what is missing. Items are not promises.

## Done in 0.1.0 (previously on this list)
- Real-data evaluation on a 300-table PubTables-1M subset, Tesseract and PaddleOCR numbers, verified TEDS/GriTS, frontend code splitting.

## Next
- **Independent real-data evaluation.** The PubTables-1M subset is in-distribution for the pretrained model. Evaluate on data the models did not
  train on (for example other FinTabNet.c splits after checking overlap, or ICDAR tables), and add page-level detection on real pages.
- **A real fine-tune** on real data with logged curves (the pipeline and a 2-epoch smoke run exist; nothing was trained to convergence). CPU-only
  fine-tuning of the structure model was not attempted in 0.1.0.
- **Tesseract on low-resolution scans:** test upscaling and binarisation (CER 0.49 on the 72 dpi crops).
- **Authentication and multi-user support** (currently trusted-network only).
- **Orientation 180 degrees** and per-table rotation handling.
- **Multi-page and cross-page tables.**
- Re-check unfixed Debian CVEs and the pip-vendored setuptools entry in `.trivyignore` on each release.

## Later
- Faster OCR path for scans (batching, lighter PaddleOCR models) and a GPU-tested Docker image.
- ROCm / DirectML verification on AMD hardware, documented only after it has been run.
- Cell-level learned confidence calibration (confidence currently misses dropped diacritics).
- Table-to-formula export (computed totals), and per-document-type post-processing rules.

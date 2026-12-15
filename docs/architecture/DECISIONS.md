# Architecture decisions and dependency/licence verification

Verified on 2026-12-15 against the Hugging Face Hub API and package metadata unless noted.

## Deviations from the requested stack

| Requested | Decision | Reason |
|---|---|---|
| PyMuPDF | **pypdfium2** (Apache-2.0 / BSD-3 via PDFium) | PyMuPDF is AGPL-3.0 (or commercial). Linking it would force the whole project to AGPL and conflicts with the proposed MIT licence. pypdfium2 provides rendering and character-level text rectangles, which is all the pipeline needs. |
| ONNX "where supported" | ONNX export is implemented as an optional extra (`ml/inference/onnx_export.py`) | Table Transformer is a DETR model; export works, but the HF post-processing stays in PyTorch. ONNX is opt-in, never the default. |
| GPU acceleration | CPU by default; `TEA_INFERENCE_DEVICE` selects `cpu`/`cuda` | Development hardware is an AMD Radeon RX 9060 XT on Windows 11 with no CUDA. ROCm/DirectML support is **not claimed** until it has been run on this hardware. |

## Model and dataset licences

| Artifact | Licence | Source |
|---|---|---|
| `microsoft/table-transformer-detection` | MIT | HF model card metadata (checked) |
| `microsoft/table-transformer-structure-recognition-v1.1-all` | MIT | HF model card metadata (checked) |
| PaddleOCR | Apache-2.0 | upstream repository (optional extra) |
| Tesseract | Apache-2.0 | optional baseline, external binary |
| PubTables-1M (`bsmock/pubtables-1m`) | CDLA-Permissive-2.0 | HF dataset card metadata (checked, commit pinned in `scripts/download_datasets.py`) |
| FinTabNet.c (`bsmock/FinTabNet.c`) | CDLA-Permissive-2.0 | HF dataset card metadata (checked, commit pinned). Original FinTabNet PDFs are distributed separately by IBM; check their terms. |
| ICDAR 2013 / 2019 table competitions | organiser terms | registration required; not downloaded by any script |

Model weights and datasets are downloaded at runtime and never committed. Hub model revisions are pinned to commit hashes in `ml/models/tatr.py` (`PINNED_REVISIONS`).

## Pipeline design

`ml/` is a plain Python package with no web dependencies. The backend (`backend/app`) imports
it; the Celery worker and the benchmark CLI use the same entry point
(`ml.pipeline.TableExtractionPipeline`). This keeps ML code testable without a database.

Coordinates: every box is `(x0, y0, x1, y1)` in **pixels of the rendered page image** at a
recorded DPI (`PageImage.dpi`), top-left origin. PDF-native text boxes are converted from PDF
points (bottom-left origin) at the boundary in `ml/documents/pdf.py`; conversion is unit-tested.

Uncertain cells are never filled with guessed values: a cell with low OCR confidence, no text
source, or conflicting assignments is flagged `needs_review`.

## Environment note

On the development machine pip's bundled CA list rejects the corporate/AV TLS-intercepting
certificate. Installing with `PIP_USE_FEATURE=truststore` (pip >= 24.2) makes pip use the OS
trust store without disabling verification.

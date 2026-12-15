# Screenshot gallery

Captured by `frontend/e2e/screenshots.spec.ts` (Playwright, Chromium, 1920x1080; mobile 390x844) from the Docker
Compose stack, after processing the synthetic examples through the real pipeline (Table Transformer + native text; Tesseract for the scans).
Regenerate with `make screenshots`. Nothing is mocked or edited.

| | |
|---|---|
| ![](01-dashboard.png) **01** Overview | ![](02-document-upload.png) **02** Upload queue |
| ![](03-document-processing.png) **03** Job running | ![](04-table-detection.png) **04** Table detection overlay |
| ![](05-structure-recognition.png) **05** Structure, merged header | ![](06-table-editor.png) **06** Editing a cell |
| ![](07-ocr-confidence.png) **07** Low-quality scan, review queue | ![](08-model-laboratory.png) **08** Model lab |
| ![](09-benchmark-results.png) **09** Benchmark results | ![](10-export-preview.png) **10** Export preview (Markdown) |
| ![](11-processing-history.png) **11** Processing history | ![](12-dark-mode.png) **12** Dark mode |
| ![](13-mobile-view.png) **13** Mobile | |

No animated GIF is included.

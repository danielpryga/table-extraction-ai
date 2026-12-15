# Pipeline

```mermaid
flowchart LR
    U[Upload] --> V{Validate<br/>content type, size,<br/>pages, pixels}
    V -->|reject| E1[4xx error envelope]
    V --> A[Analyse<br/>native / scanned / hybrid / image]
    A --> P[Preprocess<br/>orientation, deskew, perspective<br/>geometric steps skipped on native text]
    P --> D[Detect tables<br/>Table Transformer or classical]
    D --> S[Recognise structure<br/>rows, columns, headers, spans]
    S --> O[Text<br/>native layer / Tesseract / PaddleOCR]
    O --> R[Reconstruct cells<br/>assign words, spans, types]
    R --> Q[Validate<br/>confidence, straddling words,<br/>conflicts: needs_review]
    Q --> X[Export<br/>XLSX CSV JSON HTML MD Parquet]
    Q --> H[Human review and edit]
    H --> X
```

Coordinates are pixels of the working image (top-left origin). Geometric preprocessing defines that
working space; photometric preprocessing (denoise, contrast, threshold) only changes what the
models see.

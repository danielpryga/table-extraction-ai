# Data model

```mermaid
erDiagram
    documents ||--o{ document_pages : has
    documents ||--o{ processing_jobs : "processed by"
    processing_jobs ||--o{ detected_tables : produces
    processing_jobs ||--o{ processing_metrics : records
    processing_jobs ||--o{ document_pages : "page results"
    documents ||--o{ detected_tables : owns
    detected_tables ||--o{ table_cells : contains
    detected_tables ||--o{ user_corrections : "audit trail"
    document_pages ||--o{ ocr_results : "words"
    documents ||--o{ export_records : exported
    model_versions {
        string id
    }
    benchmark_runs {
        string id
    }
```

`model_versions` and `benchmark_runs` are standalone registries (jobs store the model label as text).

Tables carry an integer `version` for optimistic concurrency: a save with a stale `expected_version`
returns `409 version_conflict`. Corrections are appended to `user_corrections` so edits are auditable.

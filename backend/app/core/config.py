"""Application settings, loaded from environment variables (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TEA_", extra="ignore")

    env: Literal["development", "production", "test"] = "development"
    app_name: str = "Table Extraction AI"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_json: bool = True

    database_url: str = "sqlite:///./data/app.db"
    redis_url: str = "redis://localhost:6379/0"
    storage_dir: Path = Path("./data/storage")

    #: celery = Redis/Celery workers; thread = in-process pool (single-node, no Redis);
    #: inline = synchronous (tests).
    job_execution: Literal["celery", "thread", "inline"] = "thread"
    worker_concurrency: int = Field(default=1, ge=1, le=32)
    job_timeout_s: int = Field(default=900, ge=10)
    job_max_retries: int = Field(default=2, ge=0, le=10)

    # Upload limits
    max_upload_mb: int = Field(default=50, ge=1)
    max_pages: int = Field(default=100, ge=1)
    max_image_pixels: int = Field(default=40_000_000, ge=1_000_000)
    rate_limit_default: str = "300/minute"
    rate_limit_upload: str = "30/minute"
    rate_limit_storage: str = "memory://"  # use the redis URL when running several API workers
    trust_proxy_headers: bool = (
        False  # honour X-Forwarded-For (only behind a trusted reverse proxy)
    )

    # NoDecode: accept comma-separated env values (TEA_CORS_ORIGINS=a,b) instead of requiring JSON.
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://localhost:8080",
    ]

    # ML defaults
    inference_device: str = "cpu"  # cpu | cuda | auto
    default_ocr_engine: str = "auto"
    default_languages: Annotated[list[str], NoDecode] = ["en"]
    render_dpi: float = 200.0
    detection_threshold: float = 0.7
    structure_threshold: float = 0.6
    benchmarks_dir: Path = Path("../benchmarks/results")
    training_runs_dir: Path = Path("../runs")

    @field_validator("cors_origins", "default_languages", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        return [s.strip() for s in v.split(",") if s.strip()] if isinstance(v, str) else v

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()

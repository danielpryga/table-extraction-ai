"""Local-filesystem storage. Files are named by server-generated ids, never by user input."""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path

from PIL import Image

from app.core.config import get_settings
from app.core.security import resolve_within


class Storage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_dir).resolve()
        for sub in ("uploads", "pages", "exports"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def save_upload(self, data: bytes, ext: str) -> str:
        name = f"{uuid.uuid4().hex}{ext}"
        resolve_within(self.root, "uploads", name).write_bytes(data)
        return name

    def upload_path(self, stored_name: str) -> Path:
        return resolve_within(self.root, "uploads", stored_name)

    def read_upload(self, stored_name: str) -> bytes:
        return self.upload_path(stored_name).read_bytes()

    def save_page_image(
        self, document_id: str, job_id: str, page_index: int, image: Image.Image
    ) -> str:
        name = f"{document_id}_{job_id}_{page_index}.png"
        image.save(resolve_within(self.root, "pages", name), format="PNG", optimize=False)
        return name

    def page_image_path(self, name: str) -> Path:
        return resolve_within(self.root, "pages", name)

    def save_export(self, data: bytes, ext: str) -> str:
        name = f"{uuid.uuid4().hex}.{ext}"
        resolve_within(self.root, "exports", name).write_bytes(data)
        return name

    def delete_page_images(self, names: list[str]) -> None:
        for n in names:
            with contextlib.suppress(OSError, ValueError):
                resolve_within(self.root, "pages", n).unlink(missing_ok=True)

    def delete_document_files(self, stored_name: str, page_images: list[str]) -> None:
        with contextlib.suppress(OSError, ValueError):
            self.upload_path(stored_name).unlink(missing_ok=True)
        self.delete_page_images(page_images)

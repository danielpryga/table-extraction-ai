"""Configurable image preprocessing.

Two stages with different contracts:

* ``apply_geometric`` changes pixel geometry (orientation, deskew, perspective, resolution).
  Its output defines the *working coordinate space* used by every later stage and by the UI.
* ``apply_photometric`` changes only pixel values (denoise, contrast, threshold, morphology) and
  never geometry, so boxes stay valid.

The original document is never modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(slots=True)
class PreprocessConfig:
    # geometric
    detect_orientation: bool = True
    deskew: bool = True
    max_skew_deg: float = 10.0
    perspective: bool = False
    target_dpi: float | None = 200.0  # None disables resolution normalisation
    # photometric
    denoise: str = "none"  # none | median | nlm
    contrast: bool = False  # CLAHE
    adaptive_threshold: bool = False
    morphology: str = "none"  # none | open | close

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class GeometryInfo:
    rotation_deg: int = 0  # multiple of 90 applied (counter-clockwise)
    deskew_deg: float = 0.0
    perspective_applied: bool = False
    scale: float = 1.0


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def _binary_ink(gray: np.ndarray) -> np.ndarray:
    """Ink = 255 on white-ish background (Otsu, inverted)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def _profile_score(ink: np.ndarray) -> float:
    rows = ink.sum(axis=1).astype(np.float64)
    return float(np.var(rows))


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.25) -> float:
    """Projection-profile search: the angle whose row histogram has maximum variance.

    Returns the angle (degrees) by which the image must be rotated counter-clockwise (OpenCV
    convention) to straighten text lines. Works on a downscaled copy for speed.
    """
    h, w = gray.shape[:2]
    s = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    ink = _binary_ink(small)
    if ink.sum() == 0:
        return 0.0
    hs, ws = ink.shape
    center = (ws / 2, hs / 2)

    def score(a: float) -> float:
        m = cv2.getRotationMatrix2D(center, a, 1.0)
        return _profile_score(cv2.warpAffine(ink, m, (ws, hs), flags=cv2.INTER_NEAREST))

    coarse = np.arange(-max_angle, max_angle + 1e-9, 1.0)
    best = float(max((float(a) for a in coarse), key=score))
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, step)
    best = float(max((float(a) for a in fine if abs(a) <= max_angle), key=score, default=best))
    # Require a real gain over the unrotated image; otherwise treat as straight.
    return best if score(best) > score(0.0) * 1.02 else 0.0


def detect_orientation(gray: np.ndarray) -> int:
    """Return 0 or 90: whether text lines are horizontal or the page is rotated a quarter turn.

    Uses the ratio of horizontal vs. vertical projection-profile variance. It cannot distinguish
    0 from 180 degrees (that needs a character classifier, e.g. Tesseract OSD); this limitation
    is documented in the README.
    """
    h, w = gray.shape[:2]
    s = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    ink = _binary_ink(small).astype(np.float64)
    if ink.sum() == 0:
        return 0
    v_rows = np.var(ink.sum(axis=1))
    v_cols = np.var(ink.sum(axis=0))
    return 90 if v_cols > v_rows * 1.5 else 0


def _rotate_bound(img: np.ndarray, angle: float, fill: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(fill, fill, fill) if img.ndim == 3 else (fill,),
    )  # fmt: skip


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32
    )


def correct_perspective(img: np.ndarray, min_area_frac: float = 0.4) -> tuple[np.ndarray, bool]:
    """Warp a photographed page to a fronto-parallel view if a dominant quadrilateral is found."""
    gray = _gray(img)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area_frac * h * w:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            quad = _order_quad(approx.reshape(4, 2).astype(np.float32))
            tl, tr, br, bl = quad
            out_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
            out_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
            # Skip near-identity quads (already a straight page) to avoid pointless resampling.
            if np.abs(
                quad - np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            ).max() < 0.01 * max(h, w):
                return img, False
            if out_w < 50 or out_h < 50:
                continue
            dst = np.array(
                [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32
            )
            m = cv2.getPerspectiveTransform(quad, dst)
            return cv2.warpPerspective(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC), True
    return img, False


def apply_geometric(
    image: Image.Image, dpi: float, cfg: PreprocessConfig
) -> tuple[Image.Image, float, GeometryInfo]:
    """Return (working image, working dpi, info)."""
    arr = np.asarray(image.convert("RGB"))
    info = GeometryInfo()
    if cfg.perspective:
        arr, info.perspective_applied = correct_perspective(arr)
    if cfg.detect_orientation and detect_orientation(_gray(arr)) == 90:
        arr = np.ascontiguousarray(np.rot90(arr, 1))
        info.rotation_deg = 90
    if cfg.deskew:
        angle = estimate_skew_angle(_gray(arr), cfg.max_skew_deg)
        if abs(angle) >= 0.25:
            arr = _rotate_bound(arr, angle)
            info.deskew_deg = angle
    if cfg.target_dpi and dpi > 0 and abs(dpi - cfg.target_dpi) / cfg.target_dpi > 0.1:
        info.scale = cfg.target_dpi / dpi
        interp = cv2.INTER_AREA if info.scale < 1 else cv2.INTER_CUBIC
        arr = cv2.resize(arr, None, fx=info.scale, fy=info.scale, interpolation=interp)
        dpi = cfg.target_dpi
    return Image.fromarray(arr), dpi, info


def apply_photometric(image: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    arr = np.asarray(image.convert("RGB"))
    if cfg.denoise == "median":
        arr = cv2.medianBlur(arr, 3)
    elif cfg.denoise == "nlm":
        arr = cv2.fastNlMeansDenoisingColored(arr, None, 5, 5, 7, 21)
    elif cfg.denoise != "none":
        raise ValueError(f"Unknown denoise mode: {cfg.denoise}")
    if cfg.contrast:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if cfg.adaptive_threshold:
        g = cv2.adaptiveThreshold(
            _gray(arr), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        arr = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if cfg.morphology in {"open", "close"}:
        k = np.ones((2, 2), np.uint8)
        op = cv2.MORPH_OPEN if cfg.morphology == "open" else cv2.MORPH_CLOSE
        # Morphology on dark-ink-on-light: invert so ink is foreground, then invert back.
        arr = 255 - cv2.morphologyEx(255 - arr, op, k)
    elif cfg.morphology != "none":
        raise ValueError(f"Unknown morphology mode: {cfg.morphology}")
    return Image.fromarray(arr)

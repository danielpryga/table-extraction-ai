import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.preprocessing import (
    PreprocessConfig,
    apply_geometric,
    apply_photometric,
    detect_orientation,
    estimate_skew_angle,
)


def text_page(n_lines=14, size=(700, 500)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for i in range(n_lines):
        y = 40 + i * 28
        d.rectangle([60, y, 640, y + 10], fill="black")  # thick "text line" bars
    return img


def rotate(img: Image.Image, deg: float) -> Image.Image:
    return img.rotate(deg, expand=False, fillcolor="white", resample=Image.Resampling.BICUBIC)


@pytest.mark.parametrize("applied", [-4.0, -1.5, 2.0, 5.0])
def test_skew_estimate_recovers_known_angle(applied):
    skewed = rotate(text_page(), applied)
    est = estimate_skew_angle(np.asarray(skewed.convert("L")))
    # PIL rotates counter-clockwise for positive angles; the estimator returns the correction.
    assert est == pytest.approx(-applied, abs=0.75)


def test_straight_page_is_not_rotated():
    assert estimate_skew_angle(np.asarray(text_page().convert("L"))) == 0.0


def test_blank_page_is_safe():
    assert estimate_skew_angle(np.full((200, 200), 255, np.uint8)) == 0.0
    assert detect_orientation(np.full((200, 200), 255, np.uint8)) == 0


def test_quarter_turn_detected_and_corrected():
    page = text_page()
    assert detect_orientation(np.asarray(page.convert("L"))) == 0
    turned = page.rotate(90, expand=True)
    assert detect_orientation(np.asarray(turned.convert("L"))) == 90
    fixed, _, info = apply_geometric(turned, 200, PreprocessConfig(deskew=False, target_dpi=None))
    assert info.rotation_deg == 90 and fixed.size == page.size


def test_deskew_reduces_residual_skew():
    skewed = rotate(text_page(), 4.0)
    fixed, _, info = apply_geometric(
        skewed, 200, PreprocessConfig(detect_orientation=False, target_dpi=None)
    )
    assert abs(info.deskew_deg + 4.0) < 0.75
    assert abs(estimate_skew_angle(np.asarray(fixed.convert("L")))) <= 0.75


def test_resolution_normalisation_scales_image_and_reports_dpi():
    img = text_page()
    out, dpi, info = apply_geometric(
        img, 100, PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=200)
    )
    assert dpi == 200 and info.scale == 2.0 and out.size == (img.width * 2, img.height * 2)


def test_already_at_target_dpi_is_untouched():
    img = text_page()
    out, dpi, info = apply_geometric(
        img, 200, PreprocessConfig(detect_orientation=False, deskew=False, target_dpi=200)
    )
    assert info.scale == 1.0 and out.size == img.size and dpi == 200


def test_original_image_is_not_mutated():
    img = text_page()
    before = np.asarray(img).copy()
    apply_geometric(img, 100, PreprocessConfig())
    apply_photometric(
        img,
        PreprocessConfig(
            denoise="median", contrast=True, adaptive_threshold=True, morphology="open"
        ),
    )
    assert np.array_equal(before, np.asarray(img))


@pytest.mark.parametrize(
    "cfg",
    [
        PreprocessConfig(denoise="median"),
        PreprocessConfig(denoise="nlm"),
        PreprocessConfig(contrast=True),
        PreprocessConfig(adaptive_threshold=True),
        PreprocessConfig(morphology="close"),
    ],
)
def test_photometric_ops_keep_geometry(cfg):
    img = text_page()
    assert apply_photometric(img, cfg).size == img.size


def test_denoise_lowers_noise_variance():
    rng = np.random.default_rng(0)
    noisy = np.clip(255 - rng.normal(0, 25, (200, 200, 3)).clip(0, None), 0, 255).astype(np.uint8)
    out = np.asarray(apply_photometric(Image.fromarray(noisy), PreprocessConfig(denoise="median")))
    assert out.std() < noisy.std()


def test_adaptive_threshold_is_binary():
    out = np.asarray(apply_photometric(text_page(), PreprocessConfig(adaptive_threshold=True)))
    assert set(np.unique(out)) <= {0, 255}


def test_invalid_modes_rejected():
    with pytest.raises(ValueError):
        apply_photometric(text_page(), PreprocessConfig(denoise="bogus"))
    with pytest.raises(ValueError):
        apply_photometric(text_page(), PreprocessConfig(morphology="bogus"))

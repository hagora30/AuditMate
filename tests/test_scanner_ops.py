from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from auditmate.generator.degrade_spec import EdgeShadow, PageParams, ScannerProfile
from auditmate.generator.scanner_ops import apply_scanner_effects


def page() -> Image.Image:
    y, x = np.mgrid[:64, :80]
    rgb = np.stack((x * 3, y * 4, (x + y) * 2), axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def text_mask() -> np.ndarray:
    mask = np.zeros((64, 80), dtype=bool)
    mask[20:30, 20:45] = True
    return mask


@pytest.mark.parametrize(
    ("profile_changes", "params"),
    [
        ({}, PageParams(0, shadow=EdgeShadow("left", 20, 0.5))),
        ({"blur_sigma": 1.5}, PageParams(0)),
        ({"motion_blur": (5, 30.0)}, PageParams(0)),
        ({"resolution_factor": 0.55}, PageParams(0)),
        ({"noise_sigma": 12.0}, PageParams(0)),
        ({"saltpepper_density": 0.1}, PageParams(0)),
        ({"contrast": 1.25}, PageParams(0)),
        ({"brightness": 18.0}, PageParams(0)),
        ({"gamma": 0.75}, PageParams(0)),
        ({"grayscale": True}, PageParams(0)),
        ({"binarize_threshold": 128}, PageParams(0)),
        ({"jpeg_quality": 30}, PageParams(0)),
    ],
)
def test_each_scanner_effect_changes_pixels_and_preserves_provenance(profile_changes, params):
    source = page()
    mask = text_mask()
    profile = ScannerProfile("moderate", **profile_changes)

    output, provenance = apply_scanner_effects(
        source, profile, params, mask, master_seed=19, doc_id="inv_1"
    )

    assert output.mode == "RGB"
    assert output.size == source.size
    assert output.tobytes() != source.tobytes()
    assert np.array_equal(provenance, mask)
    assert provenance is not mask


def test_clean_profile_is_pixel_identical():
    source = page()
    output, provenance = apply_scanner_effects(
        source,
        ScannerProfile("clean"),
        PageParams(0),
        text_mask(),
        master_seed=19,
        doc_id="inv_1",
    )

    assert output.tobytes() == source.tobytes()


def test_random_scanner_effects_are_deterministic_and_page_specific():
    source = page()
    profile = ScannerProfile("severe", noise_sigma=10.0, saltpepper_density=0.02)
    mask = text_mask()
    first, _ = apply_scanner_effects(
        source, profile, PageParams(0), mask, master_seed=2026, doc_id="inv_1"
    )
    repeated, _ = apply_scanner_effects(
        source, profile, PageParams(0), mask, master_seed=2026, doc_id="inv_1"
    )
    next_page, _ = apply_scanner_effects(
        source, profile, PageParams(1), mask, master_seed=2026, doc_id="inv_1"
    )

    assert first.tobytes() == repeated.tobytes()
    assert first.tobytes() != next_page.tobytes()


def test_left_edge_shadow_darkens_left_side_not_top_to_bottom():
    source = Image.new("RGB", (80, 64), "white")
    output, _ = apply_scanner_effects(
        source,
        ScannerProfile("mild"),
        PageParams(0, shadow=EdgeShadow("left", 20, 0.5)),
        text_mask(),
        master_seed=1,
        doc_id="inv_1",
    )
    pixels = np.asarray(output)

    assert pixels[:, 0].mean() < pixels[:, -1].mean()
    assert pixels[0, :].mean() == pytest.approx(pixels[-1, :].mean(), abs=1)


def test_empty_original_text_ink_is_an_explicit_failure():
    with pytest.raises(ValueError, match="original text-ink mask is empty"):
        apply_scanner_effects(
            page(),
            ScannerProfile("mild"),
            PageParams(0),
            np.zeros((64, 80), dtype=bool),
            master_seed=1,
            doc_id="inv_1",
        )


def test_invalid_page_or_provenance_is_rejected():
    with pytest.raises(ValueError, match="RGB page"):
        apply_scanner_effects(
            Image.new("L", (80, 64)),
            ScannerProfile("mild"),
            PageParams(0),
            text_mask(),
            master_seed=1,
            doc_id="inv_1",
        )
    with pytest.raises(ValueError, match="Boolean mask"):
        apply_scanner_effects(
            page(),
            ScannerProfile("mild"),
            PageParams(0),
            np.zeros((2, 2), dtype=bool),
            master_seed=1,
            doc_id="inv_1",
        )

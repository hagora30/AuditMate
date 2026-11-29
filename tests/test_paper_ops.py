from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from auditmate.generator.degrade_spec import (
    Fold,
    PageParams,
    ScannerProfile,
    Stamp,
    Stroke,
)
from auditmate.generator.geometry import WordBox
from auditmate.generator.paper_ops import apply_paper_effects, text_ink_provenance


def page() -> Image.Image:
    image = Image.new("RGB", (120, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 20), "Invoice", fill="black")
    draw.line((0, 80, 119, 80), fill="black")
    return image


WORD = WordBox("w1", 0, 16, 16, 78, 42)


@pytest.mark.parametrize(
    ("profile", "params"),
    [
        (ScannerProfile("mild", tint_kind="warm", tint_strength=0.12), PageParams(0)),
        (ScannerProfile("mild", mottling_amplitude=3.0), PageParams(0)),
        (
            ScannerProfile("mild"),
            PageParams(0, folds=(Fold("horizontal", 0.5, 10, 0.1, True),)),
        ),
        (
            ScannerProfile("mild"),
            PageParams(
                0,
                stamps=(Stamp("ring", (60, 50), 40, 12, (30, 60, 170), 0.6, True),),
            ),
        ),
        (
            ScannerProfile("mild"),
            PageParams(
                0,
                scribbles=(Stroke(((20, 20), (40, 30), (70, 15), (95, 50)), 4, (20, 20, 20)),),
            ),
        ),
    ],
)
def test_each_paper_effect_changes_the_page_without_changing_text_provenance(profile, params):
    clean = page()
    provenance = text_ink_provenance(clean, [WORD])
    degraded, preserved = apply_paper_effects(
        clean, profile, params, provenance, master_seed=5, doc_id="inv_1"
    )

    assert degraded.size == clean.size
    assert degraded.mode == "RGB"
    assert not np.array_equal(np.asarray(degraded), np.asarray(clean))
    assert np.array_equal(preserved, provenance)
    assert preserved.dtype == np.bool_


def test_clean_level_is_pixel_identical_and_returns_an_independent_mask():
    clean = page()
    provenance = text_ink_provenance(clean, [WORD])
    result, preserved = apply_paper_effects(
        clean, ScannerProfile("clean"), PageParams(0), provenance, master_seed=42, doc_id="inv_1"
    )

    assert np.array_equal(np.asarray(result), np.asarray(clean))
    assert result is not clean
    assert np.array_equal(preserved, provenance)
    assert preserved is not provenance


def test_mottling_is_deterministic_and_uses_document_page_seed():
    clean = page()
    profile = ScannerProfile("moderate", mottling_amplitude=3.0)
    params = PageParams(0)
    mask = text_ink_provenance(clean, [WORD])
    first, _ = apply_paper_effects(clean, profile, params, mask, master_seed=2026, doc_id="inv_1")
    repeat, _ = apply_paper_effects(clean, profile, params, mask, master_seed=2026, doc_id="inv_1")
    other_page, _ = apply_paper_effects(
        clean, profile, PageParams(1), mask, master_seed=2026, doc_id="inv_1"
    )

    assert first.tobytes() == repeat.tobytes()
    assert first.tobytes() != other_page.tobytes()


def test_text_provenance_omits_dark_pixels_outside_word_boxes():
    clean = page()
    mask = text_ink_provenance(clean, [WORD])

    assert mask.any()
    assert not mask[80, :].any()


def test_empty_original_text_ink_is_an_explicit_failure():
    with pytest.raises(ValueError, match="original text-ink mask is empty"):
        text_ink_provenance(Image.new("RGB", (120, 100), "white"), [WORD])


def test_text_provenance_and_processing_reject_invalid_inputs():
    with pytest.raises(ValueError, match="unsupported page mode"):
        text_ink_provenance(Image.new("1", (120, 100)), [WORD])

    with pytest.raises(ValueError, match="Boolean mask"):
        apply_paper_effects(
            page(),
            ScannerProfile("mild"),
            PageParams(0),
            np.zeros((10, 10)),
            master_seed=1,
            doc_id="inv_1",
        )

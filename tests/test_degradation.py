from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from auditmate.generator.degradation import DegradationError, process_document_pages
from auditmate.generator.degrade_spec import DegradationConfig
from auditmate.generator.geometry import Geometry, PageSize, WordBox

SIZE = PageSize(120, 100)


def clean_page(path: Path) -> tuple[Path, Geometry, tuple[object, ...]]:
    image = Image.new("RGB", (SIZE.width, SIZE.height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 20), "Invoice", fill="black")
    draw.text((24, 60), "123", fill="black")
    words = (
        WordBox("w1", 0, 16, 16, 80, 44, block="header"),
        WordBox("w2", 0, 20, 55, 70, 80, block="header"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path, Geometry((SIZE,), words), words


@pytest.mark.parametrize("level", ["clean", "mild", "moderate", "severe"])
def test_processing_returns_transformed_geometry_sidecar_and_coverage(tmp_path, level):
    path, geometry, words = clean_page(tmp_path / "images" / "inv_1_p0.png")

    result = process_document_pages(
        (path,),
        geometry,
        words,
        doc_id="inv_1",
        master_seed=2026,
        level=level,
        config=DegradationConfig(),
    )

    assert result.geometry.pages == geometry.pages
    assert [word.id for word in result.geometry.words] == ["w1", "w2"]
    assert result.sidecar["level"] == level
    assert result.sidecar["metrics"]["c_box_min"] >= 0.98
    assert 0 <= result.sidecar["metrics"]["c_retained_mean"] <= 1
    assert result.sidecar["pages_detail"][0]["image"] == path.name
    assert len(result.sidecar["pages_detail"][0]["image_sha256"]) == 64
    json.dumps(result.sidecar)
    with Image.open(path) as image:
        assert image.size == (SIZE.width, SIZE.height)


def test_same_inputs_rebuild_identical_pixels_geometry_and_sidecar(tmp_path):
    path_a, geometry, words = clean_page(tmp_path / "a" / "inv_1_p0.png")
    path_b = tmp_path / "b" / "inv_1_p0.png"
    path_b.parent.mkdir(parents=True)
    with Image.open(path_a) as image:
        image.save(path_b, format="PNG")
    args = {
        "doc_id": "inv_1",
        "master_seed": 2026,
        "level": "moderate",
        "config": DegradationConfig(),
    }

    first = process_document_pages((path_a,), geometry, words, **args)
    second = process_document_pages((path_b,), geometry, words, **args)

    assert path_a.read_bytes() == path_b.read_bytes()
    assert first.geometry == second.geometry
    assert first.sidecar == second.sidecar


def test_clean_page_without_original_text_ink_fails_explicitly(tmp_path):
    path = tmp_path / "images" / "empty_p0.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (SIZE.width, SIZE.height), "white").save(path)
    word = WordBox("w1", 0, 10, 10, 50, 30)

    with pytest.raises(ValueError, match="original text-ink mask is empty"):
        process_document_pages(
            (path,),
            Geometry((SIZE,), (word,)),
            (word,),
            doc_id="empty",
            master_seed=1,
            level="clean",
            config=DegradationConfig(),
        )


def test_image_page_count_mismatch_is_rejected():
    with pytest.raises(DegradationError, match="image count"):
        process_document_pages(
            (),
            Geometry((SIZE,), ()),
            (),
            doc_id="d",
            master_seed=1,
            level="clean",
            config=DegradationConfig(),
        )

"""Post-render orchestration for one document's degradation and provenance checks."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from auditmate.generator.degrade_geometry import (
    box_mask,
    homography_record,
    mask_coverage,
    pil_coefficients,
    plan_geometry,
    transform_words,
)
from auditmate.generator.degrade_spec import (
    DegradationConfig,
    PageParams,
    assign_level,
    config_digest,
    sample_page_params,
    sample_scanner_profile,
)
from auditmate.generator.geometry import Geometry, PageSize, WordBox
from auditmate.generator.paper_ops import apply_paper_effects, text_ink_provenance
from auditmate.generator.scanner_ops import apply_scanner_effects

DEGRADATION_FORMAT_VERSION = "1"
INK_THRESHOLD = 128
BOX_DILATION = 2
MIN_BOX_COVERAGE = 0.98


class DegradationError(ValueError):
    """The page cannot meet a degradation gate after the configured placement attempts."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DegradedDocument:
    geometry: Geometry
    sidecar: dict[str, Any]


def _warp_page(
    image: Image.Image, matrix: np.ndarray, size: PageSize, fill: tuple[int, int, int]
) -> Image.Image:
    return image.transform(
        (size.width, size.height),
        Image.Transform.PERSPECTIVE,
        pil_coefficients(matrix),
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )


def _warp_mask(mask: np.ndarray, matrix: np.ndarray, size: PageSize) -> np.ndarray:
    source = Image.fromarray(mask.astype(np.uint8) * 255)
    warped = source.transform(
        (size.width, size.height),
        Image.Transform.PERSPECTIVE,
        pil_coefficients(matrix),
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    return np.asarray(warped) >= 128


def process_document_pages(
    image_paths: tuple[Path, ...],
    geometry: Geometry,
    words: tuple[Any, ...],
    *,
    doc_id: str,
    master_seed: int,
    level: str,
    config: DegradationConfig,
) -> DegradedDocument:
    """Degrade clean renderer PNGs, return transformed geometry and reproducibility data.

    Paper effects are applied before placement. The page and original-text provenance mask
    then receive the same accepted homography. Scanner effects run on the placed raster.
    PDFs are not inputs here and remain the clean digital render.
    """
    if len(image_paths) != len(geometry.pages):
        raise DegradationError("PAGE_COUNT", "image count does not match rendered geometry")
    if level not in config.levels:
        raise DegradationError("UNKNOWN_LEVEL", f"unknown degradation level {level!r}")

    profile = sample_scanner_profile(config, level, master_seed, doc_id)
    transformed_by_id: dict[str, WordBox] = {}
    page_records: list[dict[str, Any]] = []
    for page_index, (image_path, page_size) in enumerate(
        zip(image_paths, geometry.pages, strict=True)
    ):
        page_words = tuple(word for word in geometry.words if word.page == page_index)
        if not page_words:
            raise DegradationError(
                "PAGE_WITHOUT_WORDS", f"page {page_index} has no generated words"
            )

        with Image.open(image_path) as opened:
            clean = opened.convert("RGB")
        if clean.size != (page_size.width, page_size.height):
            raise DegradationError(
                "IMAGE_DIMENSION",
                f"page {page_index} image {clean.size}, geometry "
                f"{(page_size.width, page_size.height)}",
            )
        original_ink = text_ink_provenance(clean, page_words, threshold=INK_THRESHOLD)
        anchors = [word.bbox for word in page_words]
        accepted: tuple[PageParams, Any, list[Any]] | None = None
        for attempt in range(config.max_attempts):
            params = sample_page_params(
                config,
                level,
                master_seed,
                doc_id,
                page_index,
                (page_size.width, page_size.height),
                anchors,
                attempt,
            )
            plan = plan_geometry(
                params,
                page_words,
                page_size,
                margin=config.fit_margin,
                min_scale=config.fit_min_scale,
            )
            if not plan.ok:
                continue
            boxes = transform_words(plan.homography, page_words, page_size)
            clipped = [
                box.id
                for box in boxes
                if box.visible_fraction == 0
                or box.bbox[0] >= box.bbox[2]
                or box.bbox[1] >= box.bbox[3]
            ]
            if clipped:
                raise DegradationError(
                    "FULLY_CLIPPED_WORD",
                    f"page {page_index} has fully clipped words {clipped[:5]}",
                )
            accepted = params, plan, boxes
            break
        if accepted is None:
            raise DegradationError(
                "PLACEMENT_RETRIES_EXHAUSTED",
                f"page {page_index} did not fit after {config.max_attempts} placement attempts",
            )

        params, plan, boxes = accepted
        if level == "clean":
            placed_ink = original_ink
            scanned_page = clean
        else:
            paper_page, _ = apply_paper_effects(
                clean,
                profile,
                params,
                original_ink,
                master_seed=master_seed,
                doc_id=doc_id,
            )
            placed_page = _warp_page(paper_page, plan.homography, page_size, params.fill)
            placed_ink = _warp_mask(original_ink, plan.homography, page_size)
        if not placed_ink.any():
            raise DegradationError(
                "TEXT_INK_CLIPPED", f"page {page_index} has no visible original text ink"
            )

        box_pixels = box_mask(boxes, (page_size.height, page_size.width), dilate=BOX_DILATION)
        c_box = mask_coverage(placed_ink, box_pixels)
        if c_box < MIN_BOX_COVERAGE:
            raise DegradationError(
                "INK_COVERAGE",
                f"page {page_index} C_box={c_box:.6f} is below {MIN_BOX_COVERAGE:.2%}",
            )

        if level != "clean":
            scanned_page, _ = apply_scanner_effects(
                placed_page,
                profile,
                params,
                placed_ink,
                master_seed=master_seed,
                doc_id=doc_id,
            )
        final_dark = np.asarray(scanned_page.convert("L"), dtype=np.uint8) < INK_THRESHOLD
        c_retained = float((final_dark & placed_ink).sum()) / int(placed_ink.sum())
        if level != "clean":
            scanned_page.save(image_path, format="PNG", optimize=False)
        for original, transformed in zip(page_words, boxes, strict=True):
            transformed_by_id[original.id] = WordBox(
                id=original.id,
                page=original.page,
                x0=transformed.bbox[0],
                y0=transformed.bbox[1],
                x1=transformed.bbox[2],
                y1=transformed.bbox[3],
                block=original.block,
                lines=original.lines,
            )
        page_records.append(
            {
                "page": page_index,
                "attempt": params.attempt,
                "params": asdict(params),
                "homography": homography_record(plan.homography),
                "fit_scale": plan.fit_scale,
                "width": page_size.width,
                "height": page_size.height,
                "original_text_ink_pixels": int(original_ink.sum()),
                "placed_text_ink_pixels": int(placed_ink.sum()),
                "c_box": c_box,
                "c_retained": c_retained,
                "image": image_path.name,
                "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            }
        )

    transformed_geometry = Geometry(
        pages=geometry.pages,
        words=tuple(transformed_by_id[word.id] for word in geometry.words),
    )
    sidecar = {
        "format_version": DEGRADATION_FORMAT_VERSION,
        "spec_version": config.spec_version,
        "doc_id": doc_id,
        "level": level,
        "master_seed": master_seed,
        "seed_scheme": "sha256(master_seed:degrade:doc_id:page-or-'-':operation:attempt)",
        "config_digest": config_digest(config),
        "scanner_profile": asdict(profile),
        "metrics": {
            "pages": len(page_records),
            "c_box_min": min(page["c_box"] for page in page_records),
            "c_retained_mean": sum(page["c_retained"] for page in page_records) / len(page_records),
        },
        "pages_detail": page_records,
    }
    return DegradedDocument(transformed_geometry, sidecar)


def choose_document_level(config: DegradationConfig, master_seed: int, doc_id: str) -> str:
    """Assign each document's level independently, as specified by the sampler design."""
    return assign_level(master_seed, doc_id, config.level_weights)

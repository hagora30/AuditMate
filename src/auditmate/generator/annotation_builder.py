from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from auditmate.annotation import (
    HEADER_FIELDS,
    Annotation,
    FieldValue,
    LabelCoverage,
    LineItemRow,
    Meta,
    Page,
    Word,
)
from auditmate.generator.geometry import Geometry, WordBox, group_lines

if TYPE_CHECKING:
    from auditmate.generator.content import DocumentContent
    from auditmate.generator.html_render import FieldSurface, RenderPlan

FORMAT_VERSION = "0.2"


class AnnotationBuildError(ValueError):
    """The plan and the geometry disagree; no annotation can be built from them."""


def _field(surface: FieldSurface) -> FieldValue:
    return FieldValue(value=surface.value, surface=surface.surface, word_ids=list(surface.word_ids))


def _boxes_by_id(plan: RenderPlan, geometry: Geometry) -> dict[str, WordBox]:
    boxes: dict[str, WordBox] = {}
    for box in geometry.words:
        if box.id in boxes:
            raise AnnotationBuildError(f"word {box.id} measured more than once")
        boxes[box.id] = box
    expected = [w.id for w in plan.words]
    missing = [i for i in expected if i not in boxes]
    if missing:
        raise AnnotationBuildError(f"no box for words {missing[:5]}")
    extra = sorted(set(boxes) - set(expected))
    if extra:
        raise AnnotationBuildError(f"boxes for unexpected words {extra[:5]}")
    if [box.id for box in geometry.words] != expected:
        raise AnnotationBuildError("DOM order differs from the emission order of the plan")
    return boxes


def _block_ids(plan: RenderPlan, boxes: dict[str, WordBox]) -> dict[tuple[int, str], str]:
    """One block id per (page, block name), numbered in reading order."""
    ids: dict[tuple[int, str], str] = {}
    for word in plan.words:
        box = boxes[word.id]
        if box.block is not None and (box.page, box.block) not in ids:
            ids[(box.page, box.block)] = f"b{len(ids) + 1:02d}"
    return ids


def build_annotation(
    plan: RenderPlan,
    geometry: Geometry,
    content: DocumentContent,
    *,
    images: Sequence[str],
    seed: int,
    render_mode: Literal["digital", "scan"] = "scan",
    degradation_level: Literal["clean", "mild", "moderate", "severe"] = "clean",
) -> Annotation:
    """Join plan and geometry into an annotation with full label coverage.

    ``images`` are the page image paths as stored in the dataset (relative), one per page.
    ``seed`` is the master seed of the run. ``reading_order`` is 1-based, in the logical
    (DOM) order of the plan; ``block_id`` and ``line_id`` record the visual grouping.
    """
    if len(images) != len(geometry.pages):
        raise AnnotationBuildError(f"{len(images)} images for {len(geometry.pages)} pages")
    boxes = _boxes_by_id(plan, geometry)
    lines = group_lines(geometry.words)
    blocks = _block_ids(plan, boxes)

    words: list[Word] = []
    for order, expected in enumerate(plan.words, start=1):
        box = boxes[expected.id]
        if box.page != expected.page:
            raise AnnotationBuildError(
                f"word {expected.id} measured on page {box.page}, planned on {expected.page}"
            )
        words.append(
            Word(
                id=expected.id,
                page=box.page,
                text=expected.text,
                bbox=tuple(box.bbox),
                script=expected.script,
                block_id=blocks.get((box.page, box.block)) if box.block is not None else None,
                line_id=f"l{lines[expected.id]:02d}",
                reading_order=order,
                role=expected.role,
            )
        )

    style = plan.style
    return Annotation(
        format_version=FORMAT_VERSION,
        doc_id=plan.doc_id,
        doc_type=plan.doc_type,
        transaction_id=content.transaction_id,
        meta=Meta(
            language_config=content.language_config,
            template_id=plan.template_id,
            font_id=plan.font,
            digit_script=style.digit_script,
            number_format=style.number_format,
            date_format=style.date_format,
            render_mode=render_mode,
            degradation_level=degradation_level,
            seed=seed,
        ),
        label_coverage=LabelCoverage(
            words="ground_truth",
            annotated_fields=sorted(HEADER_FIELDS[plan.doc_type]),
            line_items="annotated",
        ),
        pages=[
            Page(page=i, width=size.width, height=size.height, image=images[i])
            for i, size in enumerate(geometry.pages)
        ],
        words=words,
        fields={name: _field(surface) for name, surface in plan.fields.items()},
        line_items=[
            LineItemRow(
                row=row.row,
                page=row.page,
                line_keys=list(row.line_keys),
                cells={column: _field(cell) for column, cell in row.cells.items()},
            )
            for row in plan.rows
        ],
    )

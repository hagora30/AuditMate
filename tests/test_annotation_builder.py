from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from auditmate.annotation import HEADER_FIELDS, Annotation
from auditmate.generator.annotation_builder import AnnotationBuildError, build_annotation
from auditmate.generator.geometry import Geometry, PageSize, WordBox

PAGE = PageSize(1654, 2340)


@dataclass(frozen=True)
class PlanWord:
    id: str
    text: str
    page: int
    role: str
    script: str
    kind: tuple | None = None


@dataclass(frozen=True)
class PlanField:
    value: str
    surface: str
    word_ids: tuple[str, ...]


@dataclass(frozen=True)
class PlanRow:
    row: int
    page: int
    line_keys: tuple[str, ...]
    cells: dict


@dataclass(frozen=True)
class Plan:
    doc_id: str = "inv_000001"
    doc_type: str = "invoice"
    template_id: str = "T1"
    font: str = "NotoNaskhArabic"
    words: tuple = ()
    fields: dict = field(default_factory=dict)
    rows: tuple = ()
    style: object = field(
        default_factory=lambda: SimpleNamespace(
            digit_script="arabic-indic", number_format="arabic_marks", date_format="dmy"
        )
    )


CONTENT = SimpleNamespace(transaction_id="txn_000001", language_config="mixed-content")


def make_plan_and_geometry(pages: int = 1):
    """Header: label + invoice number; table row on the next page when pages == 2."""
    words = (
        PlanWord("w0000", "رقم", 0, "label", "ar"),
        PlanWord("w0001", "INV-2026-00001", 0, "value", "latin", ("field", "invoice_number")),
        PlanWord("w0002", "٣٥٠٫٠٠", pages - 1, "value", "digits", ("cell", 0, "line_total")),
        PlanWord("w0003", "ورق", pages - 1, "value", "ar", ("cell", 0, "description")),
    )
    boxes = (
        WordBox("w0000", 0, 1500, 100, 1600, 140, "meta"),
        WordBox("w0001", 0, 1200, 102, 1450, 141, "meta"),
        WordBox("w0002", pages - 1, 200, 800, 330, 840, "table"),
        WordBox("w0003", pages - 1, 1300, 801, 1380, 839, "table"),
    )
    plan = Plan(
        words=words,
        fields={"invoice_number": PlanField("INV-2026-00001", "INV-2026-00001", ("w0001",))},
        rows=(
            PlanRow(
                0,
                pages - 1,
                ("item_01",),
                {
                    "line_total": PlanField("350.00", "٣٥٠٫٠٠", ("w0002",)),
                    "description": PlanField("ورق", "ورق", ("w0003",)),
                },
            ),
        ),
    )
    return plan, Geometry(pages=(PAGE,) * pages, words=boxes)


def images(n: int = 1) -> list[str]:
    return [f"images/inv_000001_p{i}.png" for i in range(n)]


def build(plan=None, geometry=None, **overrides):
    if plan is None:
        plan, geometry = make_plan_and_geometry()
    return build_annotation(
        plan, geometry, CONTENT, images=images(len(geometry.pages)), seed=2026, **overrides
    )


def test_the_annotation_is_valid_and_survives_a_round_trip():
    annotation = build()
    assert Annotation.model_validate(annotation.model_dump()) == annotation
    assert Annotation.model_validate_json(annotation.model_dump_json()) == annotation


def test_document_identity_and_meta_come_from_plan_content_and_arguments():
    annotation = build()
    assert (annotation.doc_id, annotation.doc_type) == ("inv_000001", "invoice")
    assert annotation.format_version == "0.2"
    assert annotation.transaction_id == "txn_000001"
    meta = annotation.meta
    assert meta.language_config == "mixed-content"
    assert (meta.template_id, meta.font_id, meta.seed) == ("T1", "NotoNaskhArabic", 2026)
    assert (meta.digit_script, meta.number_format, meta.date_format) == (
        "arabic-indic",
        "arabic_marks",
        "dmy",
    )
    assert (meta.render_mode, meta.degradation_level) == ("scan", "clean")


def test_render_mode_and_degradation_can_be_overridden():
    meta = build(render_mode="digital", degradation_level="mild").meta
    assert (meta.render_mode, meta.degradation_level) == ("digital", "mild")


def test_words_carry_text_boxes_script_and_role_from_plan_and_geometry():
    word = build().words[1]
    assert (word.id, word.page, word.text) == ("w0001", 0, "INV-2026-00001")
    assert word.bbox == (1200, 102, 1450, 141)
    assert (word.script, word.role) == ("latin", "value")


def test_reading_order_is_one_based_and_follows_the_plan():
    assert [w.reading_order for w in build().words] == [1, 2, 3, 4]


def test_words_on_one_row_share_a_line_and_lines_are_numbered_top_to_bottom():
    words = build().words
    assert words[0].line_id == words[1].line_id == "l01"
    assert words[2].line_id == words[3].line_id == "l02"


def test_block_ids_are_numbered_in_reading_order():
    words = build().words
    assert [w.block_id for w in words] == ["b01", "b01", "b02", "b02"]


def test_the_same_block_name_on_two_pages_gets_two_block_ids():
    plan, geometry = make_plan_and_geometry(pages=2)
    boxes = list(geometry.words)
    boxes[0] = replace(boxes[0], block="table")
    boxes[1] = replace(boxes[1], block="table")
    annotation = build(plan, replace(geometry, words=tuple(boxes)))
    assert [w.block_id for w in annotation.words] == ["b01", "b01", "b02", "b02"]


def test_a_word_without_a_block_has_no_block_id():
    plan, geometry = make_plan_and_geometry()
    boxes = list(geometry.words)
    boxes[0] = replace(boxes[0], block=None)
    annotation = build(plan, replace(geometry, words=tuple(boxes)))
    assert annotation.words[0].block_id is None
    assert annotation.words[1].block_id == "b01"


def test_fields_and_rows_are_copied_from_the_plan():
    annotation = build()
    value = annotation.fields["invoice_number"]
    assert (value.value, value.surface, value.word_ids) == (
        "INV-2026-00001",
        "INV-2026-00001",
        ["w0001"],
    )
    row = annotation.line_items[0]
    assert (row.row, row.page, row.line_keys) == (0, 0, ["item_01"])
    assert row.cells["line_total"].value == "350.00"
    assert row.cells["line_total"].surface == "٣٥٠٫٠٠"
    assert row.cells["description"].word_ids == ["w0003"]


def test_every_referenced_word_id_exists():
    annotation = build()
    known = {w.id for w in annotation.words}
    referenced = {i for f in annotation.fields.values() for i in f.word_ids}
    referenced |= {i for r in annotation.line_items for c in r.cells.values() for i in c.word_ids}
    assert referenced <= known


@pytest.mark.parametrize("doc_type", sorted(HEADER_FIELDS.keys() - {"receipt"}))
def test_coverage_is_complete_for_the_document_type(doc_type):
    plan, geometry = make_plan_and_geometry()
    coverage = build(replace(plan, doc_type=doc_type), geometry).label_coverage
    assert coverage.words == "ground_truth"
    assert coverage.line_items == "annotated"
    assert coverage.regions == "absent"
    assert coverage.annotated_fields == sorted(HEADER_FIELDS[doc_type])


def test_a_header_field_that_is_not_on_the_document_stays_annotated_as_absent():
    annotation = build()
    assert "due_date" in annotation.label_coverage.annotated_fields
    assert "due_date" not in annotation.fields


def test_pages_carry_pixel_size_and_image_path():
    plan, geometry = make_plan_and_geometry(pages=2)
    annotation = build(plan, geometry)
    assert [(p.page, p.width, p.height, p.image) for p in annotation.pages] == [
        (0, 1654, 2340, "images/inv_000001_p0.png"),
        (1, 1654, 2340, "images/inv_000001_p1.png"),
    ]
    assert [w.page for w in annotation.words] == [0, 0, 1, 1]


def test_a_word_without_a_box_is_an_error():
    plan, geometry = make_plan_and_geometry()
    with pytest.raises(AnnotationBuildError, match="no box for words"):
        build(plan, replace(geometry, words=geometry.words[:-1]))


def test_a_box_for_an_unexpected_word_is_an_error():
    plan, geometry = make_plan_and_geometry()
    extra = WordBox("w9999", 0, 10, 10, 50, 40)
    with pytest.raises(AnnotationBuildError, match="unexpected words"):
        build(plan, replace(geometry, words=(*geometry.words, extra)))


def test_a_word_measured_twice_is_an_error():
    plan, geometry = make_plan_and_geometry()
    with pytest.raises(AnnotationBuildError, match="more than once"):
        build(plan, replace(geometry, words=(*geometry.words, geometry.words[0])))


def test_a_dom_order_that_differs_from_the_plan_is_an_error():
    plan, geometry = make_plan_and_geometry()
    swapped = (geometry.words[1], geometry.words[0], *geometry.words[2:])
    with pytest.raises(AnnotationBuildError, match="DOM order"):
        build(plan, replace(geometry, words=swapped))


def test_a_word_on_a_different_page_than_planned_is_an_error():
    plan, geometry = make_plan_and_geometry(pages=2)
    moved = list(geometry.words)
    moved[0] = replace(moved[0], page=1)
    with pytest.raises(AnnotationBuildError, match="planned on 0"):
        build(plan, replace(geometry, words=tuple(moved)))


def test_the_number_of_images_must_match_the_number_of_pages():
    plan, geometry = make_plan_and_geometry(pages=2)
    with pytest.raises(AnnotationBuildError, match="1 images for 2 pages"):
        build_annotation(plan, geometry, CONTENT, images=images(1), seed=1)


def test_an_empty_box_is_rejected_by_the_annotation_model():
    plan, geometry = make_plan_and_geometry()
    boxes = list(geometry.words)
    boxes[0] = replace(boxes[0], x1=boxes[0].x0)
    with pytest.raises(ValueError, match="bbox must satisfy"):
        build(plan, replace(geometry, words=tuple(boxes)))

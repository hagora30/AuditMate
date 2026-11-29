import copy
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from auditmate.annotation import Annotation
from auditmate.validator import (
    canonical_is_valid,
    compare_values,
    is_confirmed_absent,
    reconstruct_surface,
    scorable_region_metrics,
    validate_annotation,
)

SPEC = Path(__file__).resolve().parents[1] / "docs" / "annotation-format.md"


def _word(wid, text, order, bbox=(100, 100, 200, 140), script="latin", page=0):
    return {
        "id": wid,
        "page": page,
        "text": text,
        "bbox": list(bbox),
        "script": script,
        "reading_order": order,
        "role": "value",
    }


BASE = {
    "format_version": "0.2",
    "doc_id": "inv_1",
    "doc_type": "invoice",
    "label_coverage": {
        "words": "ground_truth",
        "annotated_fields": ["invoice_number", "invoice_date", "total"],
        "line_items": "partial",
    },
    "pages": [{"page": 0, "width": 1000, "height": 1400}],
    "words": [
        _word("w1", "INV-٢٠٢٦-٠١", 1),
        _word("w2", "٣٥٠٫٠٠", 2, script="digits"),
        _word("w3", "٠٣/٠٣/٢٠٢٦", 3, script="digits"),
    ],
    "fields": {
        "invoice_number": {"value": "INV-2026-01", "surface": "INV-٢٠٢٦-٠١", "word_ids": ["w1"]},
        "total": {"value": "350.00", "surface": "٣٥٠٫٠٠", "word_ids": ["w2"]},
        "invoice_date": {"value": "2026-03-03", "surface": "٠٣/٠٣/٢٠٢٦", "word_ids": ["w3"]},
    },
}


def make(**changes):
    data = copy.deepcopy(BASE)
    for key, value in changes.items():
        data[key] = value
    return Annotation.model_validate(data)


def codes(ann):
    return {issue.code for issue in validate_annotation(ann)}


def test_baseline_annotation_is_valid():
    assert validate_annotation(make()) == []


# ------------------------------------------------- spec example agrees with code


def test_json_example_in_the_specification_validates():
    if not SPEC.exists():
        pytest.skip("docs/annotation-format.md not present")
    block = re.search(r"```json\n(.*?)\n```", SPEC.read_text(encoding="utf-8"), re.DOTALL)
    assert block, "no ```json block found in the specification"
    ann = Annotation.model_validate(json.loads(block.group(1)))
    assert validate_annotation(ann) == []


# ------------------------------------------------------------ structural models


def test_unknown_keys_are_rejected():
    data = copy.deepcopy(BASE)
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        Annotation.model_validate(data)


def test_unordered_bbox_is_rejected():
    data = copy.deepcopy(BASE)
    data["words"][0]["bbox"] = [200, 100, 100, 140]
    with pytest.raises(ValidationError):
        Annotation.model_validate(data)


def test_invalid_script_is_rejected():
    data = copy.deepcopy(BASE)
    data["words"][0]["script"] = "klingon"
    with pytest.raises(ValidationError):
        Annotation.model_validate(data)


# ---------------------------------------------------- semantic value validation


@pytest.mark.parametrize(
    ("kind", "canonical", "surface"),
    [
        ("amount", "350.00", "٣٥٠٫٠٠"),
        ("amount", "350", "350.00 EGP"),
        ("amount", "1250.50", "1.250,50"),
        ("quantity", "2", "٢"),
        ("rate", "14", "٪١٤"),
        ("date", "2026-03-03", "٣ مارس ٢٠٢٦"),
        ("date", "2026-03-03", "03/03/2026"),
        ("currency", "EGP", "ج.م"),
        ("identifier", "INV-2026-01", "INV - ٢٠٢٦ - ٠١"),
        ("text", "شركة النور", "شركة\u00a0النور"),
        ("text", "شركة النور", "شــركة النور"),
    ],
)
def test_semantically_equal_values_match(kind, canonical, surface):
    assert compare_values(kind, canonical, surface) == "match"


@pytest.mark.parametrize(
    ("kind", "canonical", "surface"),
    [
        ("amount", "350.00", "٣٥١٫٠٠"),
        ("amount", "350.00", "abc"),
        ("quantity", "2", "٣"),
        ("rate", "14", "15%"),
        ("date", "2026-03-03", "04/03/2026"),
        ("date", "2026-03-03", "٣ أبريل ٢٠٢٦"),
        ("currency", "EGP", "$"),
        ("identifier", "INV-2026-01", "INV-2026-02"),
        ("text", "شركة النور", "شركة الأمل"),
    ],
)
def test_semantically_different_values_do_not_match(kind, canonical, surface):
    assert compare_values(kind, canonical, surface) == "mismatch"


def test_ambiguous_amount_is_reported_not_resolved():
    assert compare_values("amount", "1250", "1,250") == "ambiguous"
    assert compare_values("amount", "1.250", "1,250") == "ambiguous"
    assert compare_values("amount", "125", "1,250") == "mismatch"


def test_declared_number_format_resolves_the_ambiguity_strictly():
    assert compare_values("amount", "1250", "1,250", number_format="dot_decimal") == "match"
    assert compare_values("amount", "1250", "1,250", number_format="comma_decimal") == "mismatch"
    assert compare_values("amount", "1.250", "1,250", number_format="comma_decimal") == "match"


def test_ambiguous_date_is_reported_not_resolved():
    assert compare_values("date", "2026-04-03", "03/04/2026") == "ambiguous"
    assert compare_values("date", "2026-03-04", "03/04/2026") == "ambiguous"
    assert compare_values("date", "2026-05-05", "03/04/2026") == "mismatch"


def test_declared_date_format_resolves_the_ambiguity_strictly():
    assert compare_values("date", "2026-04-03", "03/04/2026", date_format="dmy") == "match"
    assert compare_values("date", "2026-04-03", "03/04/2026", date_format="mdy") == "mismatch"
    assert compare_values("date", "2026-03-04", "03/04/2026", date_format="mdy") == "match"


def test_tax_rate_canonical_is_the_percentage_figure():
    assert compare_values("rate", "14", "14%") == "match"
    assert compare_values("rate", "14", "٪١٤") == "match"
    assert compare_values("rate", "0.14", "14%") == "mismatch"


@pytest.mark.parametrize(
    ("kind", "canonical", "ok"),
    [
        ("amount", "350.00", True),
        ("amount", "350,00", False),
        ("amount", "٣٥٠", False),
        ("date", "2026-03-03", True),
        ("date", "03/03/2026", False),
        ("date", "2026-02-30", False),
        ("date", "20260303", False),
        ("currency", "EGP", True),
        ("currency", "egp", False),
        ("currency", "EG", False),
        ("identifier", "  ", False),
    ],
)
def test_canonical_value_forms(kind, canonical, ok):
    assert canonical_is_valid(kind, canonical) is ok


def test_validator_reports_value_mismatch_with_path():
    data = copy.deepcopy(BASE)
    data["fields"]["total"]["value"] = "351.00"
    issues = validate_annotation(Annotation.model_validate(data))
    assert [(i.code, i.path) for i in issues] == [("VALUE_MISMATCH", "fields.total")]


def test_validator_reports_invalid_canonical_value():
    data = copy.deepcopy(BASE)
    data["fields"]["invoice_date"]["value"] = "03/03/2026"
    assert codes(Annotation.model_validate(data)) == {"CANONICAL_INVALID"}


# ----------------------------------------------------------- word reconstruction


def _two_word_description(order_a=3, order_b=4, listed=("wa", "wb")):
    data = copy.deepcopy(BASE)
    data["words"] += [_word("wa", "ورق", order_a, script="ar"), _word("wb", "A4", order_b)]
    data["label_coverage"]["line_items"] = "partial"
    data["line_items"] = [
        {
            "row": 0,
            "page": 0,
            "cells": {
                "description": {
                    "value": "ورق A4",
                    "surface": "ورق A4",
                    "word_ids": list(listed),
                }
            },
        }
    ]
    data["words"][2]["reading_order"] = 9  # keep the baseline date word out of the way
    return Annotation.model_validate(data)


def test_surface_is_rebuilt_from_words_in_reading_order():
    ann = _two_word_description()
    assert validate_annotation(ann) == []
    words = {w.id: w for w in ann.words}
    assert reconstruct_surface(["wa", "wb"], words) == "ورق A4"


def test_listing_order_of_word_ids_does_not_matter():
    ann = _two_word_description(listed=("wb", "wa"))
    assert validate_annotation(ann) == []


def test_reading_order_not_listing_order_decides_the_surface():
    # wb precedes wa logically, so the rebuilt text is "A4 ورق" and must not match.
    ann = _two_word_description(order_a=4, order_b=3)
    assert codes(ann) == {"SURFACE_WORD_MISMATCH"}


def test_word_text_that_differs_from_surface_is_reported():
    data = copy.deepcopy(BASE)
    data["words"][0]["text"] = "INV-٢٠٢٦-٠٢"
    assert codes(Annotation.model_validate(data)) == {"SURFACE_WORD_MISMATCH"}


def test_reference_to_missing_word_is_reported():
    data = copy.deepcopy(BASE)
    data["fields"]["total"]["word_ids"] = ["w99"]
    assert codes(Annotation.model_validate(data)) == {"UNKNOWN_WORD_ID"}


def test_word_cannot_belong_to_two_fields():
    data = copy.deepcopy(BASE)
    data["fields"]["total"]["word_ids"] = ["w1"]
    assert "WORD_REUSED" in codes(Annotation.model_validate(data))


def test_ground_truth_words_require_word_ids():
    data = copy.deepcopy(BASE)
    data["fields"]["total"]["word_ids"] = []
    assert codes(Annotation.model_validate(data)) == {"MISSING_WORD_IDS"}


# ------------------------------------------------------------------ geometry etc.


def test_box_outside_page_is_reported():
    data = copy.deepcopy(BASE)
    data["words"][0]["bbox"] = [900, 100, 1100, 140]
    assert codes(Annotation.model_validate(data)) == {"BBOX_OUT_OF_PAGE"}


def test_duplicate_word_id_is_reported():
    data = copy.deepcopy(BASE)
    data["words"].append(_word("w1", "x", 7))
    assert "DUPLICATE_WORD_ID" in codes(Annotation.model_validate(data))


def test_duplicate_reading_order_on_a_page_is_reported():
    data = copy.deepcopy(BASE)
    data["words"][1]["reading_order"] = 1
    assert codes(Annotation.model_validate(data)) == {"DUPLICATE_READING_ORDER"}


def test_word_on_undeclared_page_is_reported():
    data = copy.deepcopy(BASE)
    data["words"][0]["page"] = 3
    assert "UNKNOWN_PAGE" in codes(Annotation.model_validate(data))


def test_field_name_must_belong_to_the_document_type():
    data = copy.deepcopy(BASE)
    data["doc_type"] = "delivery_record"
    data["label_coverage"]["annotated_fields"] = ["invoice_number", "total", "invoice_date"]
    found = codes(Annotation.model_validate(data))
    assert {"UNKNOWN_FIELD", "COVERAGE_UNKNOWN_FIELD"} <= found


def test_unknown_line_item_column_is_reported():
    ann = _two_word_description()
    data = ann.model_dump()
    data["line_items"][0]["cells"]["unit_price"] = {
        "value": "25.00",
        "surface": "25.00",
        "word_ids": [],
    }
    data["doc_type"] = "delivery_record"
    data["fields"] = {}
    data["label_coverage"]["annotated_fields"] = []
    found = codes(Annotation.model_validate(data))
    assert "UNKNOWN_COLUMN" in found


# ------------------------------------------------------------------ label coverage


def test_field_with_a_value_must_be_listed_as_annotated():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["annotated_fields"] = ["invoice_number", "invoice_date"]
    assert codes(Annotation.model_validate(data)) == {"COVERAGE_FIELD_NOT_ANNOTATED"}


def test_listed_field_without_a_value_means_annotated_as_absent_and_is_valid():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["annotated_fields"].append("due_date")
    assert validate_annotation(Annotation.model_validate(data)) == []


def test_unlisted_field_is_simply_unknown_and_is_valid():
    data = copy.deepcopy(BASE)
    del data["fields"]["total"]
    data["label_coverage"]["annotated_fields"].remove("total")
    assert validate_annotation(Annotation.model_validate(data)) == []


def test_annotated_field_names_must_exist_in_the_vocabulary():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["annotated_fields"].append("shoe_size")
    assert codes(Annotation.model_validate(data)) == {"COVERAGE_UNKNOWN_FIELD"}


def test_repeated_annotated_field_is_reported():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["annotated_fields"].append("total")
    assert codes(Annotation.model_validate(data)) == {"DUPLICATE_ANNOTATED_FIELD"}


def test_unknown_line_item_coverage_forbids_rows():
    ann = _two_word_description()
    data = ann.model_dump()
    data["label_coverage"]["line_items"] = "unknown"
    assert codes(Annotation.model_validate(data)) == {"COVERAGE_LINE_ITEMS_UNKNOWN"}


def test_annotated_line_items_may_be_an_empty_list():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["line_items"] = "annotated"
    assert validate_annotation(Annotation.model_validate(data)) == []


def test_real_data_style_annotation_without_words_is_valid():
    data = {
        "format_version": "0.2",
        "doc_id": "coru_1",
        "doc_type": "invoice",
        "label_coverage": {
            "words": "absent",
            "annotated_fields": ["total"],
            "line_items": "unknown",
        },
        "pages": [{"page": 0, "width": 800, "height": 1200}],
        "fields": {"total": {"value": "350.00", "surface": "٣٥٠٫٠٠"}},
    }
    assert validate_annotation(Annotation.model_validate(data)) == []


def test_absent_words_forbid_word_ids_and_words():
    data = {
        "format_version": "0.2",
        "doc_id": "coru_1",
        "doc_type": "invoice",
        "label_coverage": {
            "words": "absent",
            "annotated_fields": ["total"],
            "line_items": "unknown",
        },
        "pages": [{"page": 0, "width": 800, "height": 1200}],
        "words": [_word("w1", "٣٥٠٫٠٠", 1, script="digits")],
        "fields": {"total": {"value": "350.00", "surface": "٣٥٠٫٠٠", "word_ids": ["w1"]}},
    }
    assert codes(Annotation.model_validate(data)) == {
        "WORDS_PRESENT_BUT_ABSENT",
        "WORD_IDS_WITHOUT_WORDS",
    }


# ------------------------------------------- declared formats in the annotation


def _with_meta(meta, **field_overrides):
    data = copy.deepcopy(BASE)
    data["meta"] = meta
    for name, (value, surface) in field_overrides.items():
        data["fields"][name]["value"] = value
        data["fields"][name]["surface"] = surface
        word_id = data["fields"][name]["word_ids"][0]
        next(w for w in data["words"] if w["id"] == word_id)["text"] = surface
    return Annotation.model_validate(data)


def test_undeclared_ambiguous_amount_gives_a_warning_not_an_error():
    ann = _with_meta({}, total=("1250", "1,250"))
    issues = validate_annotation(ann)
    assert [(i.code, i.severity) for i in issues] == [("AMBIGUOUS_NUMBER_FORMAT", "warning")]


def test_undeclared_ambiguous_date_gives_a_warning_not_an_error():
    ann = _with_meta({}, invoice_date=("2026-04-03", "03/04/2026"))
    issues = validate_annotation(ann)
    assert [(i.code, i.severity) for i in issues] == [("AMBIGUOUS_DATE_FORMAT", "warning")]


def test_declared_formats_remove_the_warning():
    meta = {"number_format": "dot_decimal", "date_format": "dmy"}
    ann = _with_meta(meta, total=("1250", "1,250"), invoice_date=("2026-04-03", "03/04/2026"))
    assert validate_annotation(ann) == []


def test_declared_format_that_contradicts_the_surface_is_an_error():
    ann = _with_meta({"number_format": "comma_decimal"}, total=("1250", "1,250"))
    assert [(i.code, i.severity) for i in validate_annotation(ann)] == [("VALUE_MISMATCH", "error")]


def test_declared_date_format_that_contradicts_the_surface_is_an_error():
    ann = _with_meta({"date_format": "mdy"}, invoice_date=("2026-04-03", "03/04/2026"))
    assert [i.code for i in validate_annotation(ann)] == ["VALUE_MISMATCH"]


def test_unknown_format_keys_in_meta_are_rejected():
    data = copy.deepcopy(BASE)
    data["meta"] = {"number_format": "swiss"}
    with pytest.raises(ValidationError):
        Annotation.model_validate(data)


# ------------------------------------------------------------- delivery records


def _delivery(cells):
    return Annotation.model_validate(
        {
            "format_version": "0.2",
            "doc_id": "dlv_1",
            "doc_type": "delivery_record",
            "label_coverage": {"words": "absent", "annotated_fields": [], "line_items": "partial"},
            "pages": [{"page": 0, "width": 800, "height": 1200}],
            "line_items": [{"row": 0, "page": 0, "line_keys": ["item_01"], "cells": cells}],
        }
    )


def test_delivery_row_separates_ordered_and_delivered_quantity():
    ann = _delivery(
        {
            "sku": {"value": "SKU-1", "surface": "SKU-1"},
            "quantity": {"value": "10", "surface": "١٠"},
            "quantity_delivered": {"value": "4", "surface": "٤"},
        }
    )
    assert validate_annotation(ann) == []


def test_delivery_record_has_no_price_columns():
    ann = _delivery({"unit_price": {"value": "25.00", "surface": "25.00"}})
    assert [i.code for i in validate_annotation(ann)] == ["UNKNOWN_COLUMN"]


def test_tax_rate_cell_on_an_invoice_row():
    def invoice(value):
        return Annotation.model_validate(
            {
                "format_version": "0.2",
                "doc_id": "inv_9",
                "doc_type": "invoice",
                "label_coverage": {
                    "words": "absent",
                    "annotated_fields": [],
                    "line_items": "partial",
                },
                "pages": [{"page": 0, "width": 800, "height": 1200}],
                "line_items": [
                    {"row": 0, "page": 0, "cells": {"tax_rate": {"value": value, "surface": "14%"}}}
                ],
            }
        )

    assert validate_annotation(invoice("14")) == []
    assert [i.code for i in validate_annotation(invoice("0.14"))] == ["VALUE_MISMATCH"]


# ------------------------------------------------- regions and the receipt type


def _receipt(regions, coverage="partial", **extra):
    data = {
        "format_version": "0.2",
        "doc_id": "coru_000211",
        "doc_type": "receipt",
        "label_coverage": {
            "words": "absent",
            "annotated_fields": [],
            "line_items": "unknown",
            "regions": coverage,
        },
        "pages": [{"page": 0, "width": 1952, "height": 4224}],
        "regions": regions,
    }
    data.update(extra)
    return Annotation.model_validate(data)


CORU_REGIONS = [
    {"id": "r0", "page": 0, "bbox": [400, 300, 1500, 560], "label": "Merchant"},
    {"id": "r1", "page": 0, "bbox": [200, 1400, 900, 1500], "label": "date"},
    {"id": "r2", "page": 0, "bbox": [300, 2600, 1700, 2750], "label": "total"},
    {"id": "r3", "page": 0, "bbox": [1000, 1400, 1700, 1500], "label": "no"},
    {"id": "r4", "page": 0, "bbox": [100, 2000, 1800, 2100], "label": "item"},
    {"id": "r5", "page": 0, "bbox": [100, 2100, 1800, 2200], "label": "item"},
]


def test_coru_style_receipt_with_regions_only_is_valid():
    assert validate_annotation(_receipt(CORU_REGIONS)) == []


def test_source_label_spelling_is_preserved_and_enforced():
    ann = _receipt([{"id": "r0", "page": 0, "bbox": [1, 1, 5, 5], "label": "merchant"}])
    assert [i.code for i in validate_annotation(ann)] == ["UNKNOWN_REGION_LABEL"]


def test_regions_are_separate_from_words_and_fields():
    # Regions need neither words nor fields, and carry no value or surface.
    ann = _receipt(CORU_REGIONS)
    assert ann.words == [] and ann.fields == {}
    with pytest.raises(ValidationError):
        _receipt([{"id": "r0", "page": 0, "bbox": [1, 1, 5, 5], "label": "date", "value": "x"}])


def test_region_outside_the_page_is_reported():
    ann = _receipt([{"id": "r0", "page": 0, "bbox": [1900, 10, 2100, 50], "label": "date"}])
    assert [i.code for i in validate_annotation(ann)] == ["BBOX_OUT_OF_PAGE"]


def test_unordered_region_bbox_is_rejected():
    with pytest.raises(ValidationError):
        _receipt([{"id": "r0", "page": 0, "bbox": [50, 10, 5, 50], "label": "date"}])


def test_duplicate_region_id_is_reported():
    regions = [CORU_REGIONS[0], {**CORU_REGIONS[1], "id": "r0"}]
    assert "DUPLICATE_REGION_ID" in codes(_receipt(regions))


def test_region_on_undeclared_page_is_reported():
    ann = _receipt([{"id": "r0", "page": 2, "bbox": [1, 1, 5, 5], "label": "date"}])
    assert "UNKNOWN_PAGE" in codes(ann)


def test_regions_require_declared_coverage():
    assert codes(_receipt(CORU_REGIONS, coverage="absent")) == {"REGIONS_PRESENT_BUT_ABSENT"}


def test_receipts_have_no_text_valued_fields_or_columns():
    ann = _receipt(
        [],
        fields={"total": {"value": "350.00", "surface": "350.00"}},
        line_items=[
            {"row": 0, "page": 0, "cells": {"description": {"value": "x", "surface": "x"}}}
        ],
    )
    found = codes(ann)
    assert {"UNKNOWN_FIELD", "COVERAGE_FIELD_NOT_ANNOTATED"} <= found
    assert {"UNKNOWN_COLUMN", "COVERAGE_LINE_ITEMS_UNKNOWN"} <= found


def test_other_document_types_keep_free_region_labels():
    data = copy.deepcopy(BASE)
    data["label_coverage"]["regions"] = "partial"
    data["regions"] = [{"id": "r0", "page": 0, "bbox": [1, 1, 5, 5], "label": "Stamp"}]
    assert validate_annotation(Annotation.model_validate(data)) == []


def test_label_coverage_defaults_to_no_regions():
    assert make().label_coverage.regions == "absent"


# ------------------------------- partial coverage never confirms an absence


def test_partial_coverage_allows_recall_only():
    assert scorable_region_metrics(_receipt(CORU_REGIONS, coverage="partial")) == {"recall"}


def test_annotated_coverage_allows_recall_and_precision():
    ann = _receipt(CORU_REGIONS, coverage="annotated")
    assert scorable_region_metrics(ann) == {"recall", "precision"}


def test_absent_coverage_allows_no_region_metrics():
    assert scorable_region_metrics(_receipt([], coverage="absent")) == set()


def test_missing_box_is_not_a_confirmed_absence_under_partial_coverage():
    without_total = [r for r in CORU_REGIONS if r["label"] != "total"]
    assert not is_confirmed_absent(_receipt(without_total, coverage="partial"), "total")


def test_missing_box_is_a_confirmed_absence_only_under_annotated_coverage():
    without_total = [r for r in CORU_REGIONS if r["label"] != "total"]
    assert is_confirmed_absent(_receipt(without_total, coverage="annotated"), "total")
    assert not is_confirmed_absent(_receipt(CORU_REGIONS, coverage="annotated"), "total")

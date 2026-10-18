import copy
import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from auditmate.annotation import Annotation
from auditmate.transaction import Tolerances, Transaction, transaction_class
from auditmate.transaction_validator import validate_transaction

SPEC = Path(__file__).resolve().parents[1] / "docs" / "reconciliation-benchmark-spec.md"


def cell(value):
    return {"value": value, "surface": value}


def annotation(doc_id, doc_type, rows, coverage="annotated"):
    return Annotation.model_validate(
        {
            "format_version": "0.2",
            "doc_id": doc_id,
            "doc_type": doc_type,
            "transaction_id": "txn_1",
            "label_coverage": {"words": "absent", "annotated_fields": [], "line_items": coverage},
            "pages": [{"page": 0, "width": 800, "height": 1200}],
            "line_items": rows,
        }
    )


def row(number, key, **cells):
    return {
        "row": number,
        "page": 0,
        "line_keys": [key] if isinstance(key, str) else key,
        "cells": {k: cell(v) for k, v in cells.items()},
    }


TXN = {
    "transaction_id": "txn_1",
    "benchmark_version": "0.1",
    "documents": [
        {"doc_id": "po_1", "doc_type": "purchase_order"},
        {"doc_id": "dlv_1", "doc_type": "delivery_record"},
        {"doc_id": "inv_1", "doc_type": "invoice"},
    ],
    "vendor": {"name": "Acme"},
    "currency": "EGP",
    "items": {
        "item_01": {
            "description": "Paper",
            "sku": "SKU-1",
            "unit": "ream",
            "origin": "ordered",
            "unit_price": "25.00",
            "ordered_quantity": "10",
            "delivered": {"dlv_1": "4"},
            "invoiced": {"inv_1": "4"},
        }
    },
    "clean": False,
    "legitimate_differences": [
        {"type": "partial_delivery", "documents": ["po_1", "dlv_1"], "item_key": "item_01"}
    ],
}

DISCREPANCY = {
    "id": "d1",
    "type": "price_differs_from_po",
    "document": "inv_1",
    "location": "line_items[0].cells.unit_price",
    "item_key": "item_01",
    "true_value": "25.00",
    "document_value": "27.50",
}


def annotations(**overrides):
    docs = {
        "po_1": annotation(
            "po_1", "purchase_order", [row(0, "item_01", quantity="10", unit_price="25.00")]
        ),
        "dlv_1": annotation(
            "dlv_1", "delivery_record", [row(0, "item_01", quantity="10", quantity_delivered="4")]
        ),
        "inv_1": annotation(
            "inv_1", "invoice", [row(0, "item_01", quantity="4", unit_price="25.00")]
        ),
    }
    docs.update(overrides)
    return docs


def make(**changes):
    data = copy.deepcopy(TXN)
    data.update(changes)
    return Transaction.model_validate(data)


def codes(txn, anns=None):
    return {issue.code for issue in validate_transaction(txn, anns)}


# ----------------------------------------------------------- tolerance boundaries


def test_default_tolerances():
    t = Tolerances()
    assert (t.line_amount, t.document_sum_per_line, t.unit_price, t.quantity) == (
        Decimal("0.01"),
        Decimal("0.01"),
        Decimal("0.01"),
        Decimal("0"),
    )


@pytest.mark.parametrize(
    ("a", "b", "ok"),
    [
        ("100.00", "100.00", True),
        ("100.00", "100.01", True),  # exactly at the tolerance
        ("100.01", "100.00", True),  # symmetric
        ("100.00", "100.011", False),  # just beyond
        ("100.00", "99.989", False),
    ],
)
def test_line_amount_boundary(a, b, ok):
    assert Tolerances().line_amount_ok(Decimal(a), Decimal(b)) is ok


@pytest.mark.parametrize(
    ("lines", "difference", "ok"),
    [
        (3, "0.03", True),  # at 0.01 x 3
        (3, "0.031", False),  # just beyond
        (1, "0.01", True),
        (1, "0.011", False),
        (10, "0.10", True),
        (10, "0.101", False),
    ],
)
def test_document_sum_tolerance_scales_with_line_count(lines, difference, ok):
    total = Decimal("1000.00")
    assert Tolerances().document_sum_ok(total, total + Decimal(difference), lines) is ok


@pytest.mark.parametrize(("b", "ok"), [("25.01", True), ("24.99", True), ("25.011", False)])
def test_unit_price_boundary(b, ok):
    assert Tolerances().unit_price_ok(Decimal("25.00"), Decimal(b)) is ok


@pytest.mark.parametrize(("b", "ok"), [("4", True), ("4.001", False), ("3.999", False)])
def test_quantity_is_exact_by_default(b, ok):
    assert Tolerances().quantity_ok(Decimal("4"), Decimal(b)) is ok


def test_tolerances_are_configurable():
    loose = Tolerances(line_amount="0.05", quantity="0.5")
    assert loose.line_amount_ok(Decimal("10.00"), Decimal("10.05"))
    assert not loose.line_amount_ok(Decimal("10.00"), Decimal("10.051"))
    assert loose.quantity_ok(Decimal("4"), Decimal("4.5"))
    assert not loose.quantity_ok(Decimal("4"), Decimal("4.51"))


def test_comparisons_refuse_floats():
    with pytest.raises(TypeError):
        Tolerances().line_amount_ok(100.0, Decimal("100.00"))
    with pytest.raises(TypeError):
        Tolerances().document_sum_ok(Decimal("1"), 1.0, 2)


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValidationError):
        Tolerances(unit_price="-0.01")


# --------------------------------------------------------- models and classes


def test_transaction_parses_with_decimal_amounts():
    txn = make()
    assert txn.items["item_01"].unit_price == Decimal("25.00")
    assert txn.items["item_01"].delivered["dlv_1"] == Decimal("4")


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        make(surprise=1)


def test_unknown_discrepancy_type_is_rejected():
    with pytest.raises(ValidationError):
        make(discrepancies=[{**DISCREPANCY, "type": "missing_delivery"}], clean=False)


def test_json_example_in_the_specification_validates():
    if not SPEC.exists():
        pytest.skip("docs/reconciliation-benchmark-spec.md not present")
    block = re.search(r"```json\n(.*?)\n```", SPEC.read_text(encoding="utf-8"), re.DOTALL)
    assert block, "no ```json block found in the specification"
    txn = Transaction.model_validate(json.loads(block.group(1)))
    assert validate_transaction(txn) == []


def test_baseline_is_valid_alone_and_with_annotations():
    txn = make()
    assert validate_transaction(txn) == []
    assert validate_transaction(txn, annotations()) == []


def test_composition_class_comes_from_the_records():
    assert transaction_class(make(clean=True, legitimate_differences=[])) == "clean"
    assert transaction_class(make()) == "legitimate_only"
    assert transaction_class(make(discrepancies=[DISCREPANCY])) == "discrepancy"


def test_clean_flag_must_agree_with_the_records():
    assert codes(make(clean=True)) == {"CLEAN_FLAG_WRONG"}
    assert codes(make(clean=False, legitimate_differences=[])) == {"CLEAN_FLAG_WRONG"}
    assert codes(make(clean=True, discrepancies=[DISCREPANCY])) == {"CLEAN_FLAG_WRONG"}


# ---------------------------------------------------------- structure rules


def test_exactly_one_purchase_order_and_at_least_one_invoice():
    docs = [d for d in TXN["documents"] if d["doc_type"] != "purchase_order"]
    assert "PO_COUNT" in codes(make(documents=docs))
    docs = [d for d in TXN["documents"] if d["doc_type"] != "invoice"]
    assert "INVOICE_COUNT" in codes(make(documents=docs))


def test_duplicate_document_ids_are_reported():
    docs = TXN["documents"] + [{"doc_id": "inv_1", "doc_type": "invoice"}]
    assert "DUPLICATE_DOCUMENT_ID" in codes(make(documents=docs))


def test_receipts_cannot_belong_to_a_transaction():
    docs = TXN["documents"] + [{"doc_id": "r_1", "doc_type": "receipt"}]
    assert "RECEIPT_IN_TRANSACTION" in codes(make(documents=docs))


def _with_item(**changes):
    items = copy.deepcopy(TXN["items"])
    items["item_01"].update(changes)
    return make(items=items)


def test_delivered_and_invoiced_must_reference_the_right_document_types():
    assert "WRONG_DOCUMENT_TYPE" in codes(_with_item(delivered={"inv_1": "4"}))
    assert "WRONG_DOCUMENT_TYPE" in codes(_with_item(invoiced={"dlv_1": "4"}))
    assert "UNKNOWN_DOCUMENT" in codes(_with_item(invoiced={"inv_9": "4"}))


def test_ordered_quantity_rules():
    assert "MISSING_ORDERED_QUANTITY" in codes(_with_item(ordered_quantity=None))
    assert "ORDERED_QUANTITY_ON_UNORDERED" in codes(_with_item(origin="unordered"))


def test_negative_quantities_are_reported():
    assert "NEGATIVE_QUANTITY" in codes(_with_item(delivered={"dlv_1": "-1"}))


# ------------------------------------------------------ discrepancy records


def test_valid_discrepancy_with_matching_annotation():
    txn = make(discrepancies=[DISCREPANCY], legitimate_differences=[])
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_01", quantity="4", unit_price="27.50")])
    )
    assert validate_transaction(txn, anns) == []


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"document": "inv_9"}, "UNKNOWN_DOCUMENT"),
        ({"item_key": "item_99"}, "UNKNOWN_ITEM_KEY"),
        ({"location": "lines[0].price"}, "LOCATION_SYNTAX"),
        ({"document_value": "25.00"}, "DISCREPANCY_NO_CHANGE"),
        ({"document": "dlv_1"}, "DISCREPANCY_WRONG_DOCUMENT_TYPE"),
        ({"compound": True}, "COMPOUND_ALONE"),
    ],
)
def test_discrepancy_record_errors(change, code):
    txn = make(discrepancies=[{**DISCREPANCY, **change}], legitimate_differences=[])
    assert code in codes(txn)


def test_duplicate_discrepancy_ids_are_reported():
    other = {**DISCREPANCY, "location": "fields.total", "type": "grand_total_error"}
    txn = make(discrepancies=[DISCREPANCY, other], legitimate_differences=[])
    assert "DUPLICATE_DISCREPANCY_ID" in codes(txn)


def test_discrepancy_location_must_exist_in_the_annotation():
    txn = make(
        discrepancies=[{**DISCREPANCY, "location": "line_items[5].cells.unit_price"}],
        legitimate_differences=[],
    )
    assert "LOCATION_NOT_FOUND" in codes(txn, annotations())
    txn = make(
        discrepancies=[{**DISCREPANCY, "location": "line_items[0].cells.line_total"}],
        legitimate_differences=[],
    )
    assert "LOCATION_NOT_FOUND" in codes(txn, annotations())


def test_field_location_must_exist_in_the_annotation():
    txn = make(
        discrepancies=[
            {
                **DISCREPANCY,
                "type": "grand_total_error",
                "location": "fields.total",
                "item_key": None,
            }
        ],
        legitimate_differences=[],
    )
    assert "LOCATION_NOT_FOUND" in codes(txn, annotations())


def test_item_key_must_be_on_the_referenced_row():
    items = copy.deepcopy(TXN["items"])
    items["item_02"] = {**items["item_01"], "invoiced": {}, "delivered": {}}
    txn = make(
        items=items,
        discrepancies=[{**DISCREPANCY, "item_key": "item_02"}],
        legitimate_differences=[],
    )
    assert "ITEM_KEY_NOT_ON_ROW" in codes(txn, annotations())


def test_legitimate_difference_references_are_checked():
    bad = [{"type": "partial_delivery", "documents": ["nope"], "item_key": "item_99"}]
    assert {"UNKNOWN_DOCUMENT", "UNKNOWN_ITEM_KEY"} <= codes(make(legitimate_differences=bad))


# -------------------------------------- annotations agree with the true state


def test_quantity_deviation_without_a_record_is_reported():
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_01", quantity="5", unit_price="25.00")])
    )
    assert "QUANTITY_DISAGREES_WITH_TRUTH" in codes(make(), anns)


def test_quantity_deviation_explained_by_a_discrepancy_is_accepted():
    d = {
        "id": "d1",
        "type": "qty_invoiced_exceeds_delivered",
        "document": "inv_1",
        "location": "line_items[0].cells.quantity",
        "item_key": "item_01",
        "true_value": "4",
        "document_value": "5",
    }
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_01", quantity="5", unit_price="25.00")])
    )
    assert validate_transaction(make(discrepancies=[d]), anns) == []


def test_quantity_deviation_explained_by_unit_conversion_is_accepted():
    conversion = {"type": "unit_conversion", "documents": ["inv_1"], "item_key": "item_01"}
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_01", quantity="2", unit_price="25.00")])
    )
    txn = make(legitimate_differences=[conversion])
    assert validate_transaction(txn, anns) == []


def test_split_rows_are_summed_per_item():
    rows = [
        row(0, "item_01", quantity="1", unit_price="25.00"),
        row(1, "item_01", quantity="3", unit_price="25.00"),
    ]
    assert (
        validate_transaction(make(), annotations(inv_1=annotation("inv_1", "invoice", rows))) == []
    )


def test_price_within_tolerance_is_accepted_and_beyond_is_not():
    def invoice(price):
        return annotations(
            inv_1=annotation(
                "inv_1", "invoice", [row(0, "item_01", quantity="4", unit_price=price)]
            )
        )

    assert validate_transaction(make(), invoice("25.01")) == []
    assert "PRICE_DISAGREES_WITH_TRUTH" in codes(make(), invoice("25.011"))


def test_price_deviation_explained_by_a_discrepancy_is_accepted():
    txn = make(discrepancies=[DISCREPANCY], legitimate_differences=[])
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_01", quantity="4", unit_price="27.50")])
    )
    assert validate_transaction(txn, anns) == []


def test_unknown_line_key_in_an_annotation_is_reported():
    anns = annotations(
        inv_1=annotation("inv_1", "invoice", [row(0, "item_77", quantity="4", unit_price="25.00")])
    )
    assert "UNKNOWN_LINE_KEY" in codes(make(), anns)


def test_annotated_document_must_carry_a_row_for_every_expected_item():
    anns = annotations(inv_1=annotation("inv_1", "invoice", []))
    assert "MISSING_ROW_FOR_ITEM" in codes(make(), anns)


def test_partial_and_unknown_coverage_skip_completeness_and_quantity_checks():
    for coverage in ("partial", "unknown"):
        empty = annotation("inv_1", "invoice", [], coverage=coverage)
        assert validate_transaction(make(), annotations(inv_1=empty)) == []
    partial_wrong_quantity = annotation(
        "inv_1", "invoice", [row(0, "item_01", quantity="9")], coverage="partial"
    )
    assert validate_transaction(make(), annotations(inv_1=partial_wrong_quantity)) == []


def test_merged_rows_are_not_attributed_to_one_item():
    items = copy.deepcopy(TXN["items"])
    items["item_02"] = {**items["item_01"], "unit_price": "5.00"}
    merged = annotation("inv_1", "invoice", [row(0, ["item_01", "item_02"], quantity="99")])
    anns = annotations(inv_1=merged)
    assert "QUANTITY_DISAGREES_WITH_TRUTH" not in codes(make(items=items), anns)


def test_annotation_identity_must_match_the_transaction():
    wrong_type = annotation("inv_1", "purchase_order", [])
    assert "ANNOTATION_DOC_TYPE_MISMATCH" in codes(make(), annotations(inv_1=wrong_type))
    wrong_id = annotation("other", "invoice", [])
    assert "ANNOTATION_ID_MISMATCH" in codes(make(), annotations(inv_1=wrong_id))
    stray = annotation("stray", "invoice", [])
    assert "UNKNOWN_DOCUMENT" in codes(make(), {**annotations(), "stray": stray})
    data = annotation("inv_1", "invoice", []).model_dump()
    data["transaction_id"] = "txn_other"
    other = Annotation.model_validate(data)
    assert "ANNOTATION_TRANSACTION_MISMATCH" in codes(make(), annotations(inv_1=other))

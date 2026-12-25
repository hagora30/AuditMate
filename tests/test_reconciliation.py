from dataclasses import replace
from decimal import Decimal

import pytest

from auditmate.reconciliation import Document, Row, quantity, reconcile
from auditmate.reconciliation_eval import evaluate, score
from auditmate.transaction import Tolerances


@pytest.fixture
def docs():
    row = Row(0, "Paper", "SKU1", "piece", "10", unit_price="2", line_total="20", tax_rate="10")
    po = Document(
        "po",
        "purchase_order",
        {"po_number": "P1", "po_date": "2026-01-02", "vendor_name": "Vendor", "currency": "EGP"},
        (row,),
    )
    delivery = Document(
        "dl",
        "delivery_record",
        {"po_number": "P1", "vendor_name": "Vendor"},
        (replace(row, quantity_delivered="10"),),
    )
    invoice = Document(
        "inv",
        "invoice",
        {
            "po_number": "P1",
            "vendor_name": "Vendor",
            "currency": "EGP",
            "invoice_number": "I1",
            "invoice_date": "2026-01-03",
            "subtotal": "20",
            "tax_total": "2",
            "total": "22",
        },
        (row,),
    )
    return po, delivery, invoice


def kinds(docs, **kwargs):
    return {f.type for f in reconcile(tuple(docs), **kwargs).findings}


def change_field(doc, **updates):
    return replace(doc, fields={**doc.fields, **updates})


def change_row(doc, **updates):
    return replace(doc, rows=(replace(doc.rows[0], **updates),))


@pytest.mark.parametrize(
    ("kind", "target", "fields", "row"),
    [
        ("qty_invoiced_exceeds_delivered", 2, {}, {"quantity": "11"}),
        ("qty_delivered_exceeds_ordered", 1, {}, {"quantity_delivered": "11"}),
        ("price_differs_from_po", 2, {}, {"unit_price": "3"}),
        ("line_total_error", 0, {}, {"line_total": "21"}),
        ("subtotal_error", 2, {"subtotal": "21", "total": "23"}, {}),
        ("tax_error", 2, {"tax_total": "3", "total": "23"}, {}),
        ("grand_total_error", 2, {"total": "23"}, {}),
        ("item_not_on_po", 2, {}, {"sku": "OTHER", "description": "Ink"}),
        ("vendor_mismatch", 2, {"vendor_name": "Other"}, {}),
        ("currency_mismatch", 2, {"currency": "USD"}, {}),
        ("invalid_po_reference", 1, {"po_number": "P2"}, {}),
        ("invoice_before_po", 2, {"invoice_date": "2026-01-01"}, {}),
        ("sku_conflict", 1, {}, {"sku": "OTHER"}),
    ],
)
def test_discrepancy_rule(docs, kind, target, fields, row):
    changed = list(docs)
    changed[target] = change_row(change_field(changed[target], **fields), **row)
    assert kind in kinds(changed)


def test_duplicate_invoice(docs):
    assert "duplicate_invoice" in kinds((*docs, replace(docs[2], doc_id="inv2")))


def test_reorder_split_and_merged(docs):
    po, delivery, invoice = docs
    other = replace(po.rows[0], row=1, sku="SKU2", description="Ink")
    po = replace(po, rows=(*po.rows, other))
    invoice = replace(
        invoice,
        rows=(
            replace(other, row=7),
            replace(po.rows[0], row=8, quantity="4"),
            replace(po.rows[0], row=9, quantity="6"),
        ),
    )
    result = reconcile((invoice, po, delivery))
    assert {(link.row, link.po_row) for link in result.links if link.document == "inv"} == {
        (7, 1),
        (8, 0),
        (9, 0),
    }
    # Without allocation a merged row cannot be distributed safely.
    merged = replace(invoice, rows=(Row(0, "Paper + Ink", "", "piece", "20"),))
    assert reconcile((po, delivery, merged)).review


def test_explicit_merged_allocations(docs):
    po, dl, inv = docs
    other = replace(po.rows[0], row=1, sku="SKU2", description="Ink")
    po = replace(po, rows=(*po.rows, other))
    merged = Row(
        7,
        "Paper + Ink",
        unit="piece",
        quantity="20",
        unit_price="2",
        line_total="40",
        allocations=((0, "10"), (1, "10")),
    )
    result = reconcile((po, dl, replace(inv, rows=(merged,))))
    assert {(link.row, link.po_row) for link in result.links if link.document == "inv"} == {
        (7, 0),
        (7, 1),
    }
    invalid = replace(merged, allocations=((0, "10"), (1, "9")))
    assert reconcile((po, dl, replace(inv, rows=(invalid,)))).status == "needs_review"


def test_rounding_within_tolerance(docs):
    po, dl, inv = docs
    inv = change_row(inv, line_total="20.01", unit_price="2")
    assert not ({"line_total_error", "price_differs_from_po"} & kinds((po, dl, inv)))
    inv = change_row(inv, line_total="20.12", unit_price="2.02")
    assert {"line_total_error", "price_differs_from_po"} <= kinds((po, dl, inv))


def test_unit_conversion_and_tolerance(docs):
    po, dl, inv = docs
    po = change_row(po, quantity="1", unit="dozen")
    dl = change_row(dl, quantity_delivered="12", unit="piece")
    inv = change_row(inv, quantity="12", unit="piece")
    assert not (
        {"qty_invoiced_exceeds_delivered", "qty_delivered_exceeds_ordered"} & kinds((po, dl, inv))
    )
    assert quantity("1", "kg") == quantity("1000", "g")
    assert quantity("1", "l") == quantity("1000", "ml")
    assert Tolerances().quantity_ok(Decimal(1), Decimal(1))


def test_missing_and_ambiguous_evidence_needs_review(docs):
    po, dl, inv = docs
    assert reconcile((po, dl, change_row(inv, unit=""))).status == "needs_review"
    ambiguous = replace(po, rows=(*po.rows, replace(po.rows[0], row=1)))
    assert reconcile((ambiguous, dl, inv)).status == "needs_review"


def test_evaluator_rejects_held_out_split_before_reading(tmp_path):
    with pytest.raises(ValueError, match="train and validation"):
        evaluate(tmp_path, tmp_path / "missing.json", "test_seen")
    assert score({("a", "b", "c")}, {("a", "b", "c")})["f1"] == 1


def test_translated_conflicting_sku_is_not_confirmed_extra(docs):
    po, dl, inv = docs
    inv = change_row(inv, sku="OTHER", description="ورق")
    result = reconcile((po, dl, inv))
    assert "item_not_on_po" not in {f.type for f in result.findings}
    assert result.status == "needs_review"


def test_repeated_row_needs_review_for_origin(docs):
    po, dl, inv = docs
    inv = replace(inv, rows=(*inv.rows, replace(inv.rows[0], row=1)))
    result = reconcile((po, dl, inv))
    assert ("item_not_on_po", "inv", "line_items[1].cells.description") in result.review_rules


def test_missing_price_unit_is_not_verified(docs):
    po, dl, inv = docs
    po, inv = change_row(po, unit=""), change_row(inv, unit="", unit_price="3")
    result = reconcile((po, dl, inv))
    assert "price_differs_from_po" not in {f.type for f in result.findings}
    assert ("price_differs_from_po", "inv", "line_items[0].cells.unit_price") in result.review_rules

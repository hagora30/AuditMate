from __future__ import annotations

import json
from copy import deepcopy
from decimal import Decimal

from auditmate.devlcodes_adapter import project_documents, project_record
from auditmate.reconciliation import reconcile
from auditmate.transaction import Tolerances


def _payload() -> dict:
    return {
        "purchase_order": {
            "po_number": "PO-1",
            "order_date": "Jun 01, 2026",
            "currency": "USD",
            "freight": 0,
            "vendor": {"name": "Vendor One"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "A",
                    "description": "Alpha",
                    "uom": "EA",
                    "qty": 2,
                    "unit_price": 5,
                    "line_total": 10,
                },
                {
                    "line_no": 2,
                    "sku": "B",
                    "description": "Beta",
                    "uom": "EA",
                    "qty": 1,
                    "unit_price": 7,
                    "line_total": 7,
                },
            ],
        },
        "warehouse_receipt": {
            "grn_number": "GRN-1",
            "po_number": "PO-1",
            "received_date": "06/02/2026",
            "freight": 0,
            "vendor": {"name": "Vendor One"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "B",
                    "description": "Beta",
                    "uom": "EA",
                    "qty_ordered": 1,
                    "qty_received": 1,
                    "qty_accepted": 1,
                    "qty_rejected": 0,
                },
                {
                    "line_no": 2,
                    "sku": "A",
                    "description": "Alpha",
                    "uom": "EA",
                    "qty_ordered": 2,
                    "qty_received": 2,
                    "qty_accepted": 2,
                    "qty_rejected": 0,
                },
            ],
        },
        "invoice": {
            "invoice_number": "INV-1",
            "invoice_date": "Jun 03, 2026",
            "po_number": "PO-1",
            "currency": "USD",
            "freight": 0,
            "subtotal": 17,
            "tax_rate": 0.08,
            "tax": 1.36,
            "total": 18.36,
            "vendor": {"name": "Vendor One"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "A",
                    "description": "Alpha",
                    "uom": "EA",
                    "qty": 2,
                    "unit_price": 5,
                    "line_total": 10,
                },
                {
                    "line_no": 2,
                    "sku": "B",
                    "description": "Beta",
                    "uom": "EA",
                    "qty": 1,
                    "unit_price": 7,
                    "line_total": 7,
                },
            ],
        },
    }


def test_label_changes_cannot_affect_engine_input_or_output() -> None:
    document_text = json.dumps(_payload())
    record = {
        "case_id": "CASE-X",
        "split": "train",
        "ground_truth_json": document_text,
        "scenario": "exact_match",
        "strict_verdict": "APPROVE",
        "tolerance_verdict": "APPROVE",
        "discrepancies_json": "[]",
    }
    changed = deepcopy(record)
    changed["scenario"] = "damaged_rejected_goods"
    changed["strict_verdict"] = "REJECT"
    changed["tolerance_verdict"] = "REJECT"
    changed["discrepancies_json"] = '[{"type":"invented"}]'
    for key in ("scenario", "strict_verdict", "tolerance_verdict", "discrepancies_json"):
        changed.pop(key)
    original = project_record(record)
    relabeled = project_record(changed)
    assert original == relabeled
    assert reconcile(original.documents, Tolerances()) == reconcile(
        relabeled.documents, Tolerances()
    )


def test_projection_uses_decimal_tax_and_matches_reordered_lines() -> None:
    projected = project_documents(_payload(), case_id="CASE-X")
    assert not projected.review_reasons
    invoice = next(d for d in projected.documents if d.kind == "invoice")
    assert invoice.rows[0].tax_rate == "8.00"
    result = reconcile(projected.documents, Tolerances())
    assert result.status == "reconciled"
    assert len(result.links) == 4


def test_unrepresentable_freight_rejected_quantity_and_missing_receipt_require_review() -> None:
    payload = _payload()
    payload["invoice"]["freight"] = Decimal("0.01")
    del payload["warehouse_receipt"]
    projected = project_documents(payload)
    assert "missing_warehouse_receipt" in projected.review_reasons
    assert any(
        reason.startswith("unsupported_nonzero_freight") for reason in projected.review_reasons
    )


def test_rejected_quantity_requires_review_and_is_not_projected_as_delivered() -> None:
    payload = _payload()
    payload["warehouse_receipt"]["lines"][0]["qty_rejected"] = Decimal("1")
    payload["warehouse_receipt"]["lines"][0]["qty_accepted"] = Decimal("0")
    projected = project_documents(payload)
    assert any(
        reason.startswith("unsupported_rejected_quantity") for reason in projected.review_reasons
    )
    delivery = next(doc for doc in projected.documents if doc.kind == "delivery_record")
    assert delivery.rows[0].quantity_delivered == "1"


def test_fractional_freight_is_not_mistaken_for_zero() -> None:
    payload = _payload()
    payload["purchase_order"]["freight"] = Decimal("0.001")
    projected = project_documents(payload)
    assert "unsupported_nonzero_freight:purchase_order" in projected.review_reasons

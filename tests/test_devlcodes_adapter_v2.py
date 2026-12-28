from __future__ import annotations

import json
from copy import deepcopy

from auditmate.devlcodes_adapter_v2 import (
    parse_source_date,
    project_documents_v2,
    project_record_v2,
)
from auditmate.reconciliation import reconcile
from auditmate.transaction import Tolerances


def _payload() -> dict:
    return {
        "purchase_order": {
            "po_number": "PO-2",
            "order_date": "Jun 06, 2026",
            "freight": 0,
            "vendor": {"name": "Vendor"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "A",
                    "description": "Item A",
                    "uom": "EA",
                    "qty": 2,
                    "unit_price": 5,
                    "line_total": 10,
                },
            ],
        },
        "warehouse_receipt": {
            "grn_number": "GRN-2",
            "po_number": "PO-2",
            "received_date": "06/24/2026",
            "freight": 0,
            "vendor": {"name": "Vendor"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "A",
                    "description": "Item A",
                    "uom": "EA",
                    "qty_ordered": 2,
                    "qty_received": 2,
                    "qty_accepted": 2,
                    "qty_rejected": 0,
                },
            ],
        },
        "invoice": {
            "invoice_number": "INV-2",
            "invoice_date": "12-Aug-2026",
            "po_number": "PO-2",
            "freight": 0,
            "subtotal": 10,
            "tax_rate": 0.08,
            "tax": 0.8,
            "total": 10.8,
            "vendor": {"name": "Vendor"},
            "lines": [
                {
                    "line_no": 1,
                    "sku": "A",
                    "description": "Item A",
                    "uom": "EA",
                    "qty": 2,
                    "unit_price": 5,
                    "line_total": 10,
                },
            ],
        },
    }


def test_v2_reads_all_observed_date_formats_and_flags_slash_conflict() -> None:
    assert parse_source_date("12-Aug-2026")[0] == "2026-08-12"
    assert parse_source_date("Jun 06, 2026")[0] == "2026-06-06"
    assert parse_source_date("2026-06-24")[0] == "2026-06-24"
    assert parse_source_date("06/24/2026")[0] == "2026-06-24"
    assert parse_source_date("06/12/2026")[0] == "2026-06-12"
    assert parse_source_date("24/06/2026")[2]


def test_usd_requires_explicit_sensitivity_assumption() -> None:
    payload = _payload()
    conservative = project_documents_v2(payload)
    assumed = project_documents_v2(payload, assume_usd=True)
    assert any(reason.startswith("missing_currency") for reason in conservative.review_reasons)
    assert not any(reason.startswith("missing_currency") for reason in assumed.review_reasons)
    assert assumed.assumptions == (
        "assume USD for this synthetic dataset; not inferred from dollar signs",
    )


def test_v2_label_changes_and_removal_do_not_change_engine_io() -> None:
    record = {
        "case_id": "CASE-V2",
        "ground_truth_json": json.dumps(_payload()),
        "scenario": "exact_match",
        "tolerance_verdict": "APPROVED",
    }
    relabeled = deepcopy(record)
    relabeled["scenario"] = "damaged_rejected_goods"
    relabeled["tolerance_verdict"] = "REJECT_QUALITY"
    relabeled.pop("scenario")
    relabeled.pop("tolerance_verdict")
    a = project_record_v2(record, assume_usd=True)
    b = project_record_v2(relabeled, assume_usd=True)
    assert a == b
    assert reconcile(a.documents, Tolerances()) == reconcile(b.documents, Tolerances())


def test_v2_rejected_quantity_still_requires_review() -> None:
    payload = _payload()
    payload["warehouse_receipt"]["lines"][0]["qty_rejected"] = 1
    payload["warehouse_receipt"]["lines"][0]["qty_accepted"] = 0
    projection = project_documents_v2(payload, assume_usd=True)
    assert any(
        reason.startswith("unsupported_rejected_quantity") for reason in projection.review_reasons
    )


def test_v2_missing_date_still_requires_review() -> None:
    payload = _payload()
    del payload["invoice"]["invoice_date"]
    projection = project_documents_v2(payload, assume_usd=True)
    assert "missing_date:invoice" in projection.review_reasons

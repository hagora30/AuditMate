"""Conservative, label-blind projection for DevLCodes structured documents.

Frozen crosswalk v1 (2026-12-27): purchase_order -> purchase_order,
warehouse_receipt -> delivery_record, invoice/duplicate_invoice -> invoice.
Source line numbers are converted from one-based to zero-based row references.
Source ``tax_rate`` is a fraction (e.g. 0.08); the AuditMate annotation contract
stores percentage points (8), so the projection multiplies by 100. That mapping
is fixed from the source schema and arithmetic, never from engine output.

Freight is outside the AuditMate reconciliation taxonomy. Any nonzero observed
freight, absent receipt, or nonzero rejected quantity / accepted-vs-received
mismatch requires review. No scenario, discrepancy label, or verdict is accepted
by these functions. The evaluator is a separate module and may read labels.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from auditmate.reconciliation import Document, Row


@dataclass(frozen=True)
class Projection:
    documents: tuple[Document, ...]
    review_reasons: tuple[str, ...]
    unmapped_observations: tuple[str, ...]


def _decimal_text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite():
        return None
    return format(number, "f")


def _date_text(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _header_fields(role: str, raw: Mapping[str, Any]) -> dict[str, str]:
    fields: dict[str, str] = {}
    mapping = {
        "po_number": "po_number",
        "invoice_number": "invoice_number",
        "grn_number": "delivery_number",
    }
    for key, target in mapping.items():
        value = raw.get(key)
        if value is not None and str(value).strip():
            fields[target] = str(value).strip()

    vendor = raw.get("vendor")
    buyer = raw.get("buyer")
    if isinstance(vendor, Mapping) and vendor.get("name"):
        fields["vendor_name"] = str(vendor["name"]).strip()
    if isinstance(buyer, Mapping) and buyer.get("name"):
        fields["buyer_name"] = str(buyer["name"]).strip()

    date_key = {
        "purchase_order": "order_date",
        "invoice": "invoice_date",
        "warehouse_receipt": "received_date",
    }[role]
    date_target = {
        "purchase_order": "po_date",
        "invoice": "invoice_date",
        "warehouse_receipt": "delivery_date",
    }[role]
    parsed_date = _date_text(raw.get(date_key))
    if parsed_date:
        fields[date_target] = parsed_date
    if role != "warehouse_receipt" and raw.get("currency"):
        fields["currency"] = str(raw["currency"]).strip().upper()

    if role == "invoice":
        for source, target in (("subtotal", "subtotal"), ("tax", "tax_total"), ("total", "total")):
            value = _decimal_text(raw.get(source))
            if value is not None:
                fields[target] = value
    elif role == "purchase_order":
        value = _decimal_text(raw.get("total"))
        if value is not None:
            fields["total"] = value
    return fields


def _rows(role: str, raw: Mapping[str, Any]) -> tuple[Row, ...]:
    rows = []
    tax_rate = _decimal_text(raw.get("tax_rate"))
    if tax_rate is not None:
        tax_rate = format(Decimal(tax_rate) * Decimal(100), "f")
    for index, item in enumerate(raw.get("lines", [])):
        if not isinstance(item, Mapping):
            continue
        source_row = item.get("line_no", index + 1)
        try:
            row_number = max(0, int(source_row) - 1)
        except (TypeError, ValueError):
            row_number = index
        description = str(item.get("description") or "").strip()
        sku = str(item.get("sku") or "").strip()
        unit = str(item.get("uom") or "").strip()
        quantity = _decimal_text(item.get("qty"))
        delivered = _decimal_text(item.get("qty_received")) if role == "warehouse_receipt" else None
        unit_price = _decimal_text(item.get("unit_price"))
        line_total = _decimal_text(item.get("line_total"))
        rows.append(
            Row(
                row=row_number,
                description=description,
                sku=sku,
                unit=unit,
                quantity=quantity,
                quantity_delivered=delivered,
                unit_price=unit_price,
                line_total=line_total,
                tax_rate=tax_rate if role == "invoice" else None,
            )
        )
    return tuple(rows)


def project_documents(
    document_payload: str | Mapping[str, Any], *, case_id: str = "case"
) -> Projection:
    """Project source document contents only; labels are not an input to this API."""
    raw = (
        json.loads(document_payload, parse_float=Decimal)
        if isinstance(document_payload, str)
        else document_payload
    )
    if not isinstance(raw, Mapping):
        raise ValueError("document payload must be an object")
    reasons: list[str] = []
    unmapped: list[str] = []
    documents: list[Document] = []
    roles = ("purchase_order", "warehouse_receipt", "invoice", "duplicate_invoice")
    for role in roles:
        source_role = "invoice" if role == "duplicate_invoice" else role
        document = raw.get(role)
        if document is None:
            continue
        if not isinstance(document, Mapping):
            reasons.append(f"invalid_document:{role}")
            continue
        if source_role in {"purchase_order", "invoice"} and not document.get("currency"):
            reasons.append(f"missing_currency:{role}")
            unmapped.append(f"{role}.currency")
        date_key = {
            "purchase_order": "order_date",
            "invoice": "invoice_date",
            "warehouse_receipt": "received_date",
        }[source_role]
        if (
            source_role in {"purchase_order", "invoice"}
            and _date_text(document.get(date_key)) is None
        ):
            reasons.append(f"missing_or_unparseable_date:{role}")
            unmapped.append(f"{role}.{date_key}")
        if source_role in {"invoice", "purchase_order"}:
            freight_text = _decimal_text(document.get("freight"))
            if freight_text is None:
                reasons.append(f"unknown_freight:{role}")
                unmapped.append(f"{role}.freight")
            elif Decimal(freight_text) != 0:
                reasons.append(f"unsupported_nonzero_freight:{role}")
                unmapped.append(f"{role}.freight")
        if source_role == "warehouse_receipt":
            for index, item in enumerate(document.get("lines", [])):
                if not isinstance(item, Mapping):
                    reasons.append(f"invalid_delivery_line:{index}")
                    continue
                rejected_text = _decimal_text(item.get("qty_rejected"))
                received = _decimal_text(item.get("qty_received"))
                accepted = _decimal_text(item.get("qty_accepted"))
                if rejected_text is None or received is None or accepted is None:
                    reasons.append(f"incomplete_acceptance_quantities:{index}")
                    unmapped.extend(
                        (
                            f"warehouse_receipt.lines[{index}].qty_accepted",
                            f"warehouse_receipt.lines[{index}].qty_rejected",
                        )
                    )
                elif Decimal(rejected_text) > 0 or Decimal(received) != Decimal(accepted):
                    reasons.append(f"unsupported_rejected_quantity:{index}")
                    unmapped.extend(
                        (
                            f"warehouse_receipt.lines[{index}].qty_accepted",
                            f"warehouse_receipt.lines[{index}].qty_rejected",
                        )
                    )
        kind = "delivery_record" if source_role == "warehouse_receipt" else source_role
        doc_number = (
            document.get("po_number")
            if kind == "purchase_order"
            else document.get("grn_number")
            if kind == "delivery_record"
            else document.get("invoice_number")
        ) or role
        documents.append(
            Document(
                doc_id=f"{case_id}:{role}:{doc_number}",
                kind=kind,
                fields=_header_fields(source_role, document),
                rows=_rows(source_role, document),
            )
        )

    if raw.get("warehouse_receipt") is None:
        reasons.append("missing_warehouse_receipt")
        unmapped.append("warehouse_receipt")
    return Projection(
        tuple(documents), tuple(dict.fromkeys(reasons)), tuple(dict.fromkeys(unmapped))
    )


def project_record(record: Mapping[str, Any]) -> Projection:
    """Project a dataset row using only its ID and structured document payload."""
    if "ground_truth_json" not in record:
        raise ValueError("record has no structured document payload")
    return project_documents(
        record["ground_truth_json"], case_id=str(record.get("case_id", "case"))
    )

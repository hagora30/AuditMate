from __future__ import annotations

from decimal import Decimal

from auditmate.generator.content import DocLine, compute_totals, line_total
from auditmate.generator.sampler import SampledTransaction
from auditmate.validator import Issue

_ZERO = Decimal(0)


def _issue(code: str, path: str, message: str) -> Issue:
    return Issue(code, path, message)


def _per_item(lines: list[DocLine], field: str) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    for line in lines:
        value = getattr(line, field)
        if value is not None and len(line.item_keys) == 1:
            totals[line.item_keys[0]] = totals.get(line.item_keys[0], _ZERO) + value
    return totals


def detected_legitimate(sampled: SampledTransaction) -> set[tuple[str, str | None]]:
    """Legitimate differences exhibited by the contents, as (type, item_key) pairs."""
    txn, docs = sampled.transaction, sampled.documents
    found: set[tuple[str, str | None]] = set()
    for key, item in txn.items.items():
        delivered_docs = [d for d in item.delivered if item.delivered[d] > 0]
        delivered = sum(item.delivered.values(), _ZERO)
        invoiced = sum(item.invoiced.values(), _ZERO)
        if item.ordered_quantity is not None and delivered < item.ordered_quantity:
            found.add(("partial_delivery", key))
        if len(delivered_docs) > 1:
            found.add(("multi_shipment", key))
        if invoiced < delivered:
            found.add(("partial_invoicing", key))
        descriptions = {
            line.description for doc in docs.values() for line in doc.lines if key in line.item_keys
        }
        if len(descriptions) > 1:
            found.add(("description_variant", key))
        for ref in txn.documents:
            if ref.doc_type == "invoice":
                rows = [ln for ln in docs[ref.doc_id].lines if ln.item_keys == [key]]
                if len(rows) > 1:
                    found.add(("split_line", key))
    if len({doc.vendor.name for doc in docs.values()}) > 1:
        found.add(("vendor_script_variant", None))
    return found


def check_sampled(sampled: SampledTransaction) -> list[Issue]:
    txn, docs = sampled.transaction, sampled.documents
    issues: list[Issue] = []
    rate = sampled.tax_rate

    if set(docs) != {ref.doc_id for ref in txn.documents}:
        issues.append(_issue("DOCUMENT_SET", "documents", "contents and transaction list differ"))
        return issues
    names = {txn.vendor.name, *txn.vendor.aliases}
    for ref in txn.documents:
        doc = docs[ref.doc_id]
        path = ref.doc_id
        if doc.doc_type != ref.doc_type:
            issues.append(_issue("DOC_TYPE", path, f"{doc.doc_type} != {ref.doc_type}"))
        if doc.transaction_id != txn.transaction_id:
            issues.append(_issue("TRANSACTION_ID", path, doc.transaction_id))
        if doc.currency != txn.currency:
            issues.append(_issue("CURRENCY", path, f"{doc.currency} != {txn.currency}"))
        if doc.vendor.name not in names:
            issues.append(_issue("VENDOR_NAME", path, doc.vendor.name))
        for line in doc.lines:
            for key in line.item_keys:
                if key not in txn.items:
                    issues.append(_issue("UNKNOWN_ITEM_KEY", path, key))
                elif line.sku is not None and line.sku != txn.items[key].sku:
                    issues.append(_issue("SKU", path, f"{line.sku} != {txn.items[key].sku}"))
            known = [key for key in line.item_keys if key in txn.items]
            if line.unit_price is not None and known:
                item = txn.items[known[0]]
                if line.unit_price != item.unit_price:
                    issues.append(
                        _issue("UNIT_PRICE", path, f"{line.unit_price} != {item.unit_price}")
                    )
                if line.line_total != line_total(line.quantity, line.unit_price):
                    issues.append(_issue("LINE_TOTAL", path, f"{line.line_total}"))
                if line.tax_rate != rate:
                    issues.append(_issue("TAX_RATE", path, f"{line.tax_rate} != {rate}"))
        if doc.doc_type != "delivery_record":
            expected = compute_totals((ln.line_total for ln in doc.lines), rate)
            if (doc.subtotal, doc.tax_total, doc.total) != expected:
                issues.append(
                    _issue(
                        "TOTALS", path, f"{(doc.subtotal, doc.tax_total, doc.total)} != {expected}"
                    )
                )

    ordered = {k: i.ordered_quantity for k, i in txn.items.items()}
    for ref in txn.documents:
        doc = docs[ref.doc_id]
        if ref.doc_type == "purchase_order":
            if _per_item(doc.lines, "quantity") != ordered:
                issues.append(_issue("PO_QUANTITY", ref.doc_id, "differs from ordered quantities"))
        elif ref.doc_type == "delivery_record":
            truth = {
                k: i.delivered[ref.doc_id]
                for k, i in txn.items.items()
                if ref.doc_id in i.delivered
            }
            if _per_item(doc.lines, "quantity_delivered") != truth:
                issues.append(_issue("DELIVERED_QUANTITY", ref.doc_id, "differs from ground truth"))
            shown = _per_item(doc.lines, "quantity")
            if shown and shown != {k: ordered[k] for k in truth}:
                issues.append(
                    _issue("DELIVERY_ORDERED_QUANTITY", ref.doc_id, "differs from the order")
                )
        else:
            truth = {
                k: i.invoiced[ref.doc_id] for k, i in txn.items.items() if ref.doc_id in i.invoiced
            }
            if _per_item(doc.lines, "quantity") != truth:
                issues.append(_issue("INVOICED_QUANTITY", ref.doc_id, "differs from ground truth"))

    for key, item in txn.items.items():
        delivered = sum(item.delivered.values(), _ZERO)
        invoiced = sum(item.invoiced.values(), _ZERO)
        if item.ordered_quantity is not None and delivered > item.ordered_quantity:
            issues.append(_issue("QUANTITY_RULE", key, "delivered exceeds ordered"))
        if invoiced > delivered:
            issues.append(_issue("QUANTITY_RULE", key, "invoiced exceeds delivered"))

    po = next(ref for ref in txn.documents if ref.doc_type == "purchase_order")
    invoice = next(ref for ref in txn.documents if ref.doc_type == "invoice")
    deliveries = [ref for ref in txn.documents if ref.doc_type == "delivery_record"]
    po_doc, inv_doc = docs[po.doc_id], docs[invoice.doc_id]
    if po_doc.requested_delivery_date is None or po_doc.requested_delivery_date < po_doc.date:
        issues.append(_issue("DATES", po.doc_id, "requested delivery before the order"))
    for ref in deliveries:
        if docs[ref.doc_id].date <= po_doc.date or docs[ref.doc_id].date > inv_doc.date:
            issues.append(_issue("DATES", ref.doc_id, "delivery outside order and invoice dates"))
    if inv_doc.date < po_doc.date:
        issues.append(_issue("DATES", invoice.doc_id, "invoice before the order"))
    delivery_dates = [docs[ref.doc_id].date for ref in deliveries]
    if delivery_dates != sorted(delivery_dates):
        issues.append(_issue("DATES", "deliveries", "shipment dates are not ordered"))

    if txn.discrepancies:
        issues.append(_issue("DISCREPANCY", "transaction", "sampler must not inject discrepancies"))
    recorded = {(d.type, d.item_key) for d in txn.legitimate_differences}
    detected = detected_legitimate(sampled)
    if recorded != detected:
        message = f"recorded {sorted(recorded, key=str)} != detected {sorted(detected, key=str)}"
        issues.append(_issue("LEGITIMATE_RECORDS", "transaction", message))
    return issues

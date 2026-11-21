"""Deterministic post-sampling injection of reconciliation discrepancies.

The sampler remains a source of clean and legitimate-only transactions. This module
mutates a sampled transaction only after sampling and records every change separately
from the true-state item table.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from dataclasses import replace
from decimal import Decimal

from auditmate.generator.content import DocLine, DocumentContent, compute_totals, line_total
from auditmate.generator.sampler import SampledTransaction
from auditmate.transaction import (
    Discrepancy,
    DocumentRef,
    ItemTruth,
    Transaction,
)

DISCREPANCY_TYPES = (
    "qty_invoiced_exceeds_delivered",
    "qty_delivered_exceeds_ordered",
    "price_differs_from_po",
    "line_total_error",
    "subtotal_error",
    "tax_error",
    "grand_total_error",
    "duplicate_invoice",
    "item_not_on_po",
    "vendor_mismatch",
    "currency_mismatch",
    "invalid_po_reference",
    "invoice_before_po",
    "sku_conflict",
)


class InjectionError(ValueError):
    """No valid target exists for the requested discrepancy type."""


def _rng(sampled: SampledTransaction, discrepancy_type: str) -> random.Random:
    raw = f"{sampled.transaction.seed}:{sampled.split}:{sampled.index}:{discrepancy_type}"
    return random.Random(int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big"))


def _replace_doc(sampled: SampledTransaction, doc: DocumentContent) -> SampledTransaction:
    documents = dict(sampled.documents)
    documents[doc.doc_id] = doc
    return replace(sampled, documents=documents)


def _record(
    txn: Transaction,
    discrepancy_type: str,
    document: str,
    location: str,
    truth: object,
    observed: object,
    item_key: str | None = None,
) -> Transaction:
    discrepancy = Discrepancy(
        id=f"d{len(txn.discrepancies) + 1}",
        type=discrepancy_type,
        document=document,
        location=location,
        item_key=item_key,
        true_value=str(truth),
        document_value=str(observed),
    )
    return txn.model_copy(
        update={"clean": False, "discrepancies": [*txn.discrepancies, discrepancy]}
    )


def _with_txn(sampled: SampledTransaction, txn: Transaction) -> SampledTransaction:
    return replace(sampled, transaction=txn)


def _reprice(doc: DocumentContent, lines: list[DocLine], tax_rate: Decimal) -> DocumentContent:
    subtotal, tax_total, total = compute_totals((line.line_total for line in lines), tax_rate)
    return doc.model_copy(
        update={"lines": lines, "subtotal": subtotal, "tax_total": tax_total, "total": total}
    )


def _change_line(lines: list[DocLine], predicate, **updates) -> tuple[list[DocLine], int, DocLine]:
    for index, line in enumerate(lines):
        if predicate(line):
            changed = line.model_copy(update=updates)
            return [*lines[:index], changed, *lines[index + 1 :]], index, line
    raise InjectionError("no eligible line item")


def inject_discrepancy(sampled: SampledTransaction, discrepancy_type: str) -> SampledTransaction:
    """Inject one discrepancy without changing the true-state item values.

    Random choices derive only from the transaction's stable seed, index and requested
    type. Types with prerequisites fail explicitly instead of silently returning clean.
    """
    if discrepancy_type not in DISCREPANCY_TYPES:
        raise ValueError(f"unknown discrepancy type {discrepancy_type!r}")
    if sampled.transaction.discrepancies:
        raise InjectionError("injection expects a sampler output with no discrepancies")
    rng = _rng(sampled, discrepancy_type)
    txn, docs = sampled.transaction, sampled.documents
    invoice = next(docs[r.doc_id] for r in txn.documents if r.doc_type == "invoice")
    po = next(docs[r.doc_id] for r in txn.documents if r.doc_type == "purchase_order")
    deliveries = [docs[r.doc_id] for r in txn.documents if r.doc_type == "delivery_record"]

    if discrepancy_type in {"qty_invoiced_exceeds_delivered", "qty_delivered_exceeds_ordered"}:
        if discrepancy_type == "qty_invoiced_exceeds_delivered":
            candidates = [line for line in invoice.lines if line.quantity is not None]
            if not candidates:
                raise InjectionError("invoice has no quantity line")
            line = rng.choice(candidates)
            key = line.item_keys[0]
            item = txn.items[key]
            delivered = sum(item.delivered.values(), Decimal(0))
            quantity = max(line.quantity, delivered) + Decimal(1)
            lines, index, _ = _change_line(
                invoice.lines, lambda row: row is line, quantity=quantity
            )
            observed, truth = quantity, line.quantity
            target = invoice
            column = "quantity"
        else:
            eligible = [(doc, line) for doc in deliveries for line in doc.lines]
            if not eligible:
                raise InjectionError("transaction has no delivered line")
            target, line = rng.choice(eligible)
            key = line.item_keys[0]
            item = txn.items[key]
            quantity = (
                max(line.quantity_delivered or Decimal(0), item.ordered_quantity or Decimal(0)) + 1
            )
            lines, index, _ = _change_line(
                target.lines,
                lambda row: row is line,
                quantity_delivered=quantity,
            )
            observed, truth, column = quantity, line.quantity_delivered, "quantity_delivered"
        txn = _record(
            txn,
            discrepancy_type,
            target.doc_id,
            f"line_items[{index}].cells.{column}",
            truth,
            observed,
            key,
        )
        if target.doc_type != "delivery_record":
            target = _reprice(target, lines, sampled.tax_rate)
        else:
            target = target.model_copy(update={"lines": lines})
        return _with_txn(_replace_doc(sampled, target), txn)

    if discrepancy_type == "price_differs_from_po":
        candidates = [line for line in invoice.lines if line.unit_price is not None]
        if not candidates:
            raise InjectionError("invoice has no priced line")
        line = rng.choice(candidates)
        observed = line.unit_price + max(Decimal("1.00"), abs(line.unit_price) / 10)
        changed_total = line_total(line.quantity or Decimal(0), observed)
        lines, index, _ = _change_line(
            invoice.lines, lambda row: row is line, unit_price=observed, line_total=changed_total
        )
        key = line.item_keys[0]
        txn = _record(
            txn,
            discrepancy_type,
            invoice.doc_id,
            f"line_items[{index}].cells.unit_price",
            txn.items[key].unit_price,
            observed,
            key,
        )
        return _with_txn(_replace_doc(sampled, _reprice(invoice, lines, sampled.tax_rate)), txn)

    if discrepancy_type == "line_total_error":
        target = rng.choice([invoice, po])
        candidates = [line for line in target.lines if line.line_total is not None]
        if not candidates:
            raise InjectionError("document has no line total")
        line = rng.choice(candidates)
        observed = line.line_total + Decimal("1.00")
        lines, index, _ = _change_line(target.lines, lambda row: row is line, line_total=observed)
        txn = _record(
            txn,
            discrepancy_type,
            target.doc_id,
            f"line_items[{index}].cells.line_total",
            line.line_total,
            observed,
            line.item_keys[0],
        )
        return _with_txn(_replace_doc(sampled, _reprice(target, lines, sampled.tax_rate)), txn)

    if discrepancy_type in {"subtotal_error", "tax_error", "grand_total_error"}:
        if discrepancy_type == "subtotal_error":
            observed = invoice.subtotal + Decimal("1.00")
            changes = {"subtotal": observed, "total": observed + invoice.tax_total}
            name, truth = "subtotal", invoice.subtotal
        elif discrepancy_type == "tax_error":
            observed = invoice.tax_total + Decimal("1.00")
            changes = {"tax_total": observed, "total": invoice.subtotal + observed}
            name, truth = "tax_total", invoice.tax_total
        else:
            observed = invoice.total + Decimal("1.00")
            changes, name, truth = {"total": observed}, "total", invoice.total
        invoice = invoice.model_copy(update=changes)
        txn = _record(txn, discrepancy_type, invoice.doc_id, f"fields.{name}", truth, observed)
        return _with_txn(_replace_doc(sampled, invoice), txn)

    if discrepancy_type == "duplicate_invoice":
        duplicate_id = f"{invoice.doc_id}x"
        if duplicate_id in docs:
            raise InjectionError("duplicate invoice id already exists")
        duplicate = invoice.model_copy(update={"doc_id": duplicate_id})
        number = invoice.number
        duplicate_truth = f"{number}-DUP"
        # Its document number repeats the original invoice; its discrepancy records the
        # counterfactual unique invoice number implied by a non-duplicate transaction.
        txn = txn.model_copy(
            update={
                "documents": [*txn.documents, DocumentRef(doc_id=duplicate_id, doc_type="invoice")],
                "items": {
                    key: item.model_copy(
                        update={
                            "invoiced": {
                                **item.invoiced,
                                duplicate_id: item.invoiced.get(invoice.doc_id, Decimal(0)),
                            }
                        }
                    )
                    for key, item in txn.items.items()
                },
            }
        )
        txn = _record(
            txn,
            discrepancy_type,
            duplicate_id,
            "fields.invoice_number",
            duplicate_truth,
            number,
        )
        return _with_txn(_replace_doc(sampled, duplicate), txn)

    if discrepancy_type == "item_not_on_po":
        key = f"extra_{sampled.index:06d}"
        if key in txn.items:
            raise InjectionError("unordered item key already exists")
        source = rng.choice(invoice.lines)
        line = source.model_copy(
            update={
                "item_keys": [key],
                "quantity": Decimal(1),
                "line_total": source.unit_price,
            }
        )
        lines = [*invoice.lines, line]
        item_source = txn.items[source.item_keys[0]]
        items = dict(txn.items)
        items[key] = ItemTruth(
            description=line.description,
            sku=line.sku,
            unit=line.unit,
            origin="unordered",
            unit_price=item_source.unit_price,
            invoiced={invoice.doc_id: Decimal(1)},
        )
        txn = txn.model_copy(update={"items": items})
        txn = _record(
            txn,
            discrepancy_type,
            invoice.doc_id,
            f"line_items[{len(lines) - 1}].cells.description",
            "not on invoice",
            line.description,
            key,
        )
        return _with_txn(_replace_doc(sampled, _reprice(invoice, lines, sampled.tax_rate)), txn)

    if discrepancy_type == "vendor_mismatch":
        target = rng.choice(list(docs.values()))
        old = target.vendor
        mismatched = old.model_copy(update={"name": f"{old.name} Ltd"})
        target = target.model_copy(update={"vendor": mismatched})
        txn = _record(
            txn, discrepancy_type, target.doc_id, "fields.vendor_name", old.name, mismatched.name
        )
        return _with_txn(_replace_doc(sampled, target), txn)

    if discrepancy_type == "currency_mismatch":
        changed = "USD" if invoice.currency != "USD" else "EUR"
        invoice = invoice.model_copy(update={"currency": changed})
        txn = _record(
            txn, discrepancy_type, invoice.doc_id, "fields.currency", txn.currency, changed
        )
        return _with_txn(_replace_doc(sampled, invoice), txn)

    if discrepancy_type == "invalid_po_reference":
        target = rng.choice([invoice, *deliveries])
        old = target.po_number
        if old is None:
            raise InjectionError("target document has no PO reference")
        changed = f"INVALID-{old}"
        target = target.model_copy(update={"po_number": changed})
        txn = _record(txn, discrepancy_type, target.doc_id, "fields.po_number", po.number, changed)
        return _with_txn(_replace_doc(sampled, target), txn)

    if discrepancy_type == "invoice_before_po":
        early = po.date - dt.timedelta(days=1)
        invoice = invoice.model_copy(update={"date": early})
        txn = _record(
            txn,
            discrepancy_type,
            invoice.doc_id,
            "fields.invoice_date",
            po.date.isoformat(),
            early.isoformat(),
        )
        return _with_txn(_replace_doc(sampled, invoice), txn)

    # sku_conflict: an invoice or shipment row differs from its matching counterpart.
    pairs = [
        (doc, line, other_line)
        for doc in [invoice]
        for line in doc.lines
        for other in [invoice, *deliveries]
        if other.doc_id != doc.doc_id
        for other_line in other.lines
        if set(line.item_keys) & set(other_line.item_keys)
    ]
    if not pairs:
        raise InjectionError("no cross-document matching row for SKU conflict")
    target, line, other_line = rng.choice(pairs)
    observed = f"CONFLICT-{other_line.sku or line.sku or line.item_keys[0]}"
    lines, index, _ = _change_line(target.lines, lambda row: row is line, sku=observed)
    key = line.item_keys[0]
    txn = _record(
        txn,
        discrepancy_type,
        target.doc_id,
        f"line_items[{index}].cells.sku",
        txn.items[key].sku,
        observed,
        key,
    )
    return _with_txn(_replace_doc(sampled, target.model_copy(update={"lines": lines})), txn)

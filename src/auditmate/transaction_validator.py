from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation

from auditmate.annotation import Annotation, LineItemRow
from auditmate.transaction import (
    DISCREPANCY_DOCUMENT_TYPES,
    DocumentRef,
    Transaction,
    transaction_class,
)
from auditmate.validator import Issue

_FIELD_LOCATION = re.compile(r"fields\.([a-z_]+)")
_CELL_LOCATION = re.compile(r"line_items\[(\d+)\]\.cells\.([a-z_]+)")

_QUANTITY_COLUMN = {
    "purchase_order": "quantity",
    "invoice": "quantity",
    "delivery_record": "quantity_delivered",
}


def validate_transaction(
    txn: Transaction, annotations: Mapping[str, Annotation] | None = None
) -> list[Issue]:
    issues: list[Issue] = []
    documents = _check_documents(txn, issues)
    _check_items(txn, documents, issues)
    _check_clean_flag(txn, issues)
    _check_discrepancies(txn, documents, annotations or {}, issues)
    _check_legitimate_differences(txn, documents, issues)
    if annotations:
        _check_annotations(txn, documents, annotations, issues)
    return issues


# ---------------------------------------------------------------- structure


def _check_documents(txn: Transaction, issues: list[Issue]) -> dict[str, DocumentRef]:
    documents: dict[str, DocumentRef] = {}
    for ref in txn.documents:
        if ref.doc_id in documents:
            issues.append(Issue("DUPLICATE_DOCUMENT_ID", f"documents[{ref.doc_id}]", "repeated"))
        documents[ref.doc_id] = ref
    kinds = [ref.doc_type for ref in documents.values()]
    if kinds.count("purchase_order") != 1:
        issues.append(
            Issue(
                "PO_COUNT",
                "documents",
                f"need exactly one purchase order, found {kinds.count('purchase_order')}",
            )
        )
    if kinds.count("invoice") < 1:
        issues.append(Issue("INVOICE_COUNT", "documents", "need at least one invoice"))
    if "receipt" in kinds:
        issues.append(Issue("RECEIPT_IN_TRANSACTION", "documents", "receipts are real-data only"))
    return documents


def _check_items(txn: Transaction, documents: dict[str, DocumentRef], issues: list[Issue]) -> None:
    for key, item in txn.items.items():
        path = f"items.{key}"
        if item.origin == "ordered" and item.ordered_quantity is None:
            issues.append(Issue("MISSING_ORDERED_QUANTITY", path, "ordered item needs a quantity"))
        if item.origin == "unordered" and item.ordered_quantity is not None:
            issues.append(
                Issue("ORDERED_QUANTITY_ON_UNORDERED", path, "unordered item has no PO quantity")
            )
        amounts = [item.ordered_quantity, *item.delivered.values(), *item.invoiced.values()]
        if any(a is not None and a < 0 for a in amounts):
            issues.append(Issue("NEGATIVE_QUANTITY", path, "quantities must not be negative"))
        for doc_id in item.delivered:
            _check_reference(path + ".delivered", doc_id, "delivery_record", documents, issues)
        for doc_id in item.invoiced:
            _check_reference(path + ".invoiced", doc_id, "invoice", documents, issues)


def _check_reference(
    path: str,
    doc_id: str,
    expected_type: str,
    documents: dict[str, DocumentRef],
    issues: list[Issue],
) -> None:
    ref = documents.get(doc_id)
    if ref is None:
        issues.append(Issue("UNKNOWN_DOCUMENT", path, f"{doc_id!r} is not a transaction document"))
    elif ref.doc_type != expected_type:
        issues.append(
            Issue(
                "WRONG_DOCUMENT_TYPE", path, f"{doc_id!r} is {ref.doc_type}, need {expected_type}"
            )
        )


def _check_clean_flag(txn: Transaction, issues: list[Issue]) -> None:
    derived = transaction_class(txn)
    if txn.clean and derived != "clean":
        issues.append(
            Issue("CLEAN_FLAG_WRONG", "clean", f"flagged clean but the records make it {derived}")
        )
    if not txn.clean and derived == "clean":
        issues.append(
            Issue("CLEAN_FLAG_WRONG", "clean", "flagged not clean but there are no records")
        )


# ------------------------------------------------------------- discrepancies


def _check_discrepancies(
    txn: Transaction,
    documents: dict[str, DocumentRef],
    annotations: Mapping[str, Annotation],
    issues: list[Issue],
) -> None:
    seen: set[str] = set()
    for d in txn.discrepancies:
        path = f"discrepancies[{d.id}]"
        if d.id in seen:
            issues.append(Issue("DUPLICATE_DISCREPANCY_ID", path, "id repeated"))
        seen.add(d.id)
        ref = documents.get(d.document)
        if ref is None:
            issues.append(Issue("UNKNOWN_DOCUMENT", path, f"{d.document!r} is not a document"))
        elif ref.doc_type not in DISCREPANCY_DOCUMENT_TYPES[d.type]:
            issues.append(
                Issue(
                    "DISCREPANCY_WRONG_DOCUMENT_TYPE",
                    path,
                    f"{d.type} cannot occur in {ref.doc_type}",
                )
            )
        if d.item_key is not None and d.item_key not in txn.items:
            issues.append(Issue("UNKNOWN_ITEM_KEY", path, f"{d.item_key!r} is not an item"))
        if d.true_value == d.document_value:
            issues.append(
                Issue("DISCREPANCY_NO_CHANGE", path, "true and document values are equal")
            )
        if d.compound and len(txn.discrepancies) < 2:
            issues.append(Issue("COMPOUND_ALONE", path, "compound needs another discrepancy"))
        _check_location(d.location, d.document, d.item_key, path, annotations, issues)


def _check_location(
    location: str,
    document: str,
    item_key: str | None,
    path: str,
    annotations: Mapping[str, Annotation],
    issues: list[Issue],
) -> None:
    field = _FIELD_LOCATION.fullmatch(location)
    cell = _CELL_LOCATION.fullmatch(location)
    if not (field or cell):
        issues.append(Issue("LOCATION_SYNTAX", path, f"unrecognised location {location!r}"))
        return
    ann = annotations.get(document)
    if ann is None:
        return
    if field:
        if field.group(1) not in ann.fields:
            issues.append(Issue("LOCATION_NOT_FOUND", path, f"{location} not in {document}"))
        return
    row = _find_row(ann, int(cell.group(1)))
    if row is None or cell.group(2) not in row.cells:
        issues.append(Issue("LOCATION_NOT_FOUND", path, f"{location} not in {document}"))
    elif item_key is not None and item_key not in row.line_keys:
        issues.append(
            Issue("ITEM_KEY_NOT_ON_ROW", path, f"row {row.row} does not carry {item_key!r}")
        )


def _find_row(ann: Annotation, row_number: int) -> LineItemRow | None:
    return next((r for r in ann.line_items if r.row == row_number), None)


def _check_legitimate_differences(
    txn: Transaction, documents: dict[str, DocumentRef], issues: list[Issue]
) -> None:
    for index, diff in enumerate(txn.legitimate_differences):
        path = f"legitimate_differences[{index}]"
        for doc_id in diff.documents:
            if doc_id not in documents:
                issues.append(Issue("UNKNOWN_DOCUMENT", path, f"{doc_id!r} is not a document"))
        if diff.item_key is not None and diff.item_key not in txn.items:
            issues.append(Issue("UNKNOWN_ITEM_KEY", path, f"{diff.item_key!r} is not an item"))


# ------------------------------------------------------ agreement with annotations


def _check_annotations(
    txn: Transaction,
    documents: dict[str, DocumentRef],
    annotations: Mapping[str, Annotation],
    issues: list[Issue],
) -> None:
    for doc_id, ann in annotations.items():
        path = f"annotations[{doc_id}]"
        ref = documents.get(doc_id)
        if ref is None:
            issues.append(Issue("UNKNOWN_DOCUMENT", path, f"{doc_id!r} is not a document"))
            continue
        if ann.doc_id != doc_id:
            issues.append(Issue("ANNOTATION_ID_MISMATCH", path, f"annotation says {ann.doc_id!r}"))
        if ann.doc_type != ref.doc_type:
            issues.append(
                Issue("ANNOTATION_DOC_TYPE_MISMATCH", path, f"{ann.doc_type} != {ref.doc_type}")
            )
        if ann.transaction_id != txn.transaction_id:
            issues.append(Issue("ANNOTATION_TRANSACTION_MISMATCH", path, f"{ann.transaction_id!r}"))
        for row in ann.line_items:
            for key in row.line_keys:
                if key not in txn.items:
                    issues.append(
                        Issue("UNKNOWN_LINE_KEY", f"{path}.line_items[{row.row}]", f"{key!r}")
                    )
        if ann.label_coverage.line_items == "unknown":
            continue
        _check_prices(txn, doc_id, ann, issues)
        if ann.label_coverage.line_items == "annotated":
            _check_rows_present(txn, ref, ann, issues)
            _check_quantities(txn, ref, ann, issues)


def _expected_keys(txn: Transaction, ref: DocumentRef) -> set[str]:
    if ref.doc_type == "purchase_order":
        return {k for k, item in txn.items.items() if item.origin == "ordered"}
    table = "delivered" if ref.doc_type == "delivery_record" else "invoiced"
    return {k for k, item in txn.items.items() if ref.doc_id in getattr(item, table)}


def _check_rows_present(
    txn: Transaction, ref: DocumentRef, ann: Annotation, issues: list[Issue]
) -> None:
    present = {key for row in ann.line_items for key in row.line_keys}
    for key in sorted(_expected_keys(txn, ref) - present):
        issues.append(
            Issue("MISSING_ROW_FOR_ITEM", f"annotations[{ref.doc_id}]", f"no row carries {key!r}")
        )


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def _explained(
    txn: Transaction, doc_id: str, key: str | None, column: str, location: str | None = None
) -> bool:
    for d in txn.discrepancies:
        if d.document != doc_id:
            continue
        if location is not None and d.location == location:
            return True
        if key is not None and d.item_key == key and d.location.endswith(f".cells.{column}"):
            return True
    return any(
        diff.type == "unit_conversion" and doc_id in diff.documents and diff.item_key == key
        for diff in txn.legitimate_differences
    )


def _check_prices(txn: Transaction, doc_id: str, ann: Annotation, issues: list[Issue]) -> None:
    if ann.doc_type not in ("purchase_order", "invoice"):
        return
    for row in ann.line_items:
        cell = row.cells.get("unit_price")
        if cell is None or len(row.line_keys) != 1 or row.line_keys[0] not in txn.items:
            continue
        observed = _decimal(cell.value)
        key = row.line_keys[0]
        expected = txn.items[key].unit_price
        location = f"line_items[{row.row}].cells.unit_price"
        if observed is None or txn.tolerances.unit_price_ok(observed, expected):
            continue
        if not _explained(txn, doc_id, key, "unit_price", location):
            issues.append(
                Issue(
                    "PRICE_DISAGREES_WITH_TRUTH",
                    f"annotations[{doc_id}].{location}",
                    f"document says {observed}, true state says {expected}, nothing explains it",
                )
            )


def _check_quantities(
    txn: Transaction, ref: DocumentRef, ann: Annotation, issues: list[Issue]
) -> None:
    column = _QUANTITY_COLUMN[ref.doc_type]
    observed: dict[str, Decimal] = {}
    for row in ann.line_items:
        cell = row.cells.get(column)
        if cell is None or len(row.line_keys) != 1 or row.line_keys[0] not in txn.items:
            continue
        amount = _decimal(cell.value)
        if amount is not None:
            observed[row.line_keys[0]] = observed.get(row.line_keys[0], Decimal(0)) + amount
    for key, total in observed.items():
        item = txn.items[key]
        if ref.doc_type == "purchase_order":
            expected = item.ordered_quantity
        elif ref.doc_type == "delivery_record":
            expected = item.delivered.get(ref.doc_id)
        else:
            expected = item.invoiced.get(ref.doc_id)
        if expected is None or txn.tolerances.quantity_ok(total, expected):
            continue
        if not _explained(txn, ref.doc_id, key, column):
            issues.append(
                Issue(
                    "QUANTITY_DISAGREES_WITH_TRUTH",
                    f"annotations[{ref.doc_id}]",
                    f"{key}: document totals {total}, true state says {expected}, "
                    "nothing explains it",
                )
            )

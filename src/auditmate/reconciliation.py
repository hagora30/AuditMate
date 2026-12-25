"""Deterministic reconciliation of observed documents. No benchmark truth inputs.

Locations refer to source row numbers. Ambiguous links are reported for review;
neither annotations' line_keys nor transaction item tables are used.

Canonical decimal strings and ISO dates are required. SKU links take priority;
fallback requires exact normalized description and compatible available unit/price.
Explicit merged allocations are supported only when their quantities sum to the
observed row quantity. Without allocation, a merged row requires review. Missing
units prevent quantity decisions. Alias lists must come from trusted configuration.
G7 may omit columns and may inject a quantity without updating its line total;
independent arithmetic findings are retained rather than masked by truth labels.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from auditmate.annotation import Annotation
from auditmate.text_norm import normalise_identifier, normalise_text
from auditmate.transaction import Tolerances

ZERO = Decimal(0)
UNITS = {
    "piece": ("count", Decimal(1)),
    "pieces": ("count", Decimal(1)),
    "dozen": ("count", Decimal(12)),
    "g": ("mass", Decimal(1)),
    "kg": ("mass", Decimal(1000)),
    "ml": ("volume", Decimal(1)),
    "l": ("volume", Decimal(1000)),
}


def key(text: str) -> str:
    return normalise_text(text).casefold()


def script(text: str) -> str | None:
    """Mixed-script descriptions cannot establish that two items differ."""
    arabic = any("\u0600" <= c <= "\u06ff" and c.isalpha() for c in text)
    latin = any(c.isascii() and c.isalpha() for c in text)
    return "ar" if arabic and not latin else "en" if latin and not arabic else None


def number(text: str | None) -> Decimal | None:
    if text is None:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def quantity(value: str | None, unit: str | None) -> tuple[str, Decimal] | None:
    n = number(value)
    if n is None or n < 0:
        return None
    u = key(unit or "")
    dimension, factor = UNITS.get(u, (f"unit:{u}", Decimal(1)))
    return (dimension, n * factor) if u else None


def unit_price(value: str | None, unit: str) -> tuple[str, Decimal] | None:
    price = number(value)
    q = quantity("1", unit)
    return (q[0], price / q[1]) if price is not None and q else None


@dataclass(frozen=True)
class Row:
    row: int
    description: str = ""
    sku: str = ""
    unit: str = ""
    quantity: str | None = None
    quantity_delivered: str | None = None
    unit_price: str | None = None
    line_total: str | None = None
    tax_rate: str | None = None
    # Optional observed allocations for a merged row, keyed by PO row number.
    # The annotation schema cannot represent these; callers must supply them
    # from an independent observed breakdown, never from line_keys.
    allocations: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class Document:
    doc_id: str
    kind: Literal["purchase_order", "delivery_record", "invoice"]
    fields: dict[str, str]
    rows: tuple[Row, ...]


def observed_document(ann: Annotation) -> Document:
    """Project only observed values; discard ground truth line_keys and metadata."""
    if ann.doc_type not in {"purchase_order", "delivery_record", "invoice"}:
        raise ValueError("unsupported document type")
    columns = set(Row.__dataclass_fields__) - {"row", "allocations"}
    return Document(
        ann.doc_id,
        ann.doc_type,
        {k: v.value for k, v in ann.fields.items()},
        tuple(
            Row(r.row, **{k: v.value for k, v in r.cells.items() if k in columns})
            for r in ann.line_items
        ),
    )


@dataclass(frozen=True)
class Finding:
    type: str
    document: str
    location: str
    expected: str
    actual: str


@dataclass(frozen=True)
class Link:
    document: str
    row: int
    po_row: int
    basis: Literal["sku", "fallback"]


def row_matches(
    row: Row, po: tuple[Row, ...], tol: Tolerances
) -> list[tuple[Row, str, str | None]]:
    """Resolve explicit observed allocations; never infer a merged allocation."""
    if row.allocations:
        by_row = {p.row: p for p in po}
        amounts = [number(q) for _, q in row.allocations]
        total = number(
            row.quantity_delivered if row.quantity_delivered is not None else row.quantity
        )
        if (
            len({i for i, _ in row.allocations}) != len(row.allocations)
            or any(i not in by_row for i, _ in row.allocations)
            or total is None
            or any(q is None or q < 0 for q in amounts)
            or abs(sum(amounts, ZERO) - total) > tol.quantity
        ):
            return []
        return [(by_row[i], "fallback", q) for i, q in row.allocations]
    p, basis = match_row(row, po, tol)
    return [(p, basis, None)] if p and basis else []


@dataclass
class Result:
    findings: list[Finding] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    review_locations: set[tuple[str, str]] = field(default_factory=set)
    review_rules: set[tuple[str, str, str]] = field(default_factory=set)

    @property
    def status(self) -> str:
        return "needs_review" if self.review else "discrepancies" if self.findings else "reconciled"


def location(row: Row, column: str) -> str:
    return f"line_items[{row.row}].cells.{column}"


def match_row(row: Row, po: tuple[Row, ...], tol: Tolerances) -> tuple[Row | None, str | None]:
    sku = normalise_identifier(row.sku).casefold()
    exact = [p for p in po if sku and normalise_identifier(p.sku).casefold() == sku]
    if exact:
        return (exact[0], "sku") if len(exact) == 1 else (None, None)
    # Require exact normalized description. Missing unit/price cannot contradict
    # a candidate, but makes the match lower confidence and potentially ambiguous.
    candidates = []
    for p in po:
        if not row.description or key(row.description) != key(p.description):
            continue
        if row.unit and p.unit and quantity("1", row.unit)[0] != quantity("1", p.unit)[0]:
            continue
        a, b = unit_price(row.unit_price, row.unit), unit_price(p.unit_price, p.unit)
        if a and b and a[0] == b[0] and not tol.unit_price_ok(a[1], b[1]):
            continue
        candidates.append(p)
    return (candidates[0], "fallback") if len(candidates) == 1 else (None, None)


def reconcile(
    documents: tuple[Document, ...],
    tolerances: Tolerances | None = None,
    vendor_aliases: tuple[str, ...] = (),
) -> Result:
    """Compare observed documents. Aliases are independently supplied configuration.

    Missing evidence and ambiguous matches require review. A merged row without
    allocation quantities cannot safely be distributed among multiple PO rows.
    """
    tol = tolerances or Tolerances()
    result = Result()
    ids = [d.doc_id for d in documents]
    orders = [d for d in documents if d.kind == "purchase_order"]
    if (
        len(set(ids)) != len(ids)
        or len(orders) != 1
        or not any(d.kind == "invoice" for d in documents)
    ):
        result.review.append("expected unique documents, one PO and at least one invoice")
        return result
    po = orders[0]
    if any(len({r.row for r in d.rows}) != len(d.rows) for d in documents):
        result.review.append("duplicate source row numbers")
        return result

    def add(kind: str, doc: Document, loc: str, expected: object, actual: object) -> None:
        f = Finding(kind, doc.doc_id, loc, str(expected), str(actual))
        if f not in result.findings:
            result.findings.append(f)

    def uncertain(doc: Document, loc: str, reason: str, rule: str | None = None) -> None:
        result.review.append(f"{doc.doc_id}:{loc}: {reason}")
        result.review_locations.add((doc.doc_id, loc))
        if rule:
            result.review_rules.add((rule, doc.doc_id, loc))

    def check_number(doc, loc, expected, actual, tolerance, kind):
        if expected is None or actual is None:
            uncertain(doc, loc, "missing or invalid numeric value", kind)
        elif abs(expected - actual) > tolerance:
            add(kind, doc, loc, expected, actual)

    # Declared aliases are optional trusted input. Without them a differing
    # script is not proof of a different identity.
    vendors = {key(a) for a in vendor_aliases} - {""}
    if not vendors:
        vendors = {key(po.fields.get("vendor_name", ""))} - {""}
    po_number = normalise_identifier(po.fields.get("po_number", ""))
    currency = key(po.fields.get("currency", ""))
    seen_numbers = set()
    seen_content = set()
    duplicates = set()
    for doc in sorted(documents, key=lambda d: d.doc_id):
        if doc.kind == "invoice":
            num = normalise_identifier(doc.fields.get("invoice_number", ""))
            vendor = key(doc.fields.get("vendor_name", ""))
            signature = (
                key(doc.fields.get("po_number", "")),
                tuple(
                    sorted(
                        (key(r.sku), key(r.description), r.quantity or "", r.unit_price or "")
                        for r in doc.rows
                    )
                ),
            )
            nkey = (vendor, num)
            ckey = (vendor, signature)
            if (num and nkey in seen_numbers) or (
                signature[0] and doc.rows and ckey in seen_content
            ):
                add("duplicate_invoice", doc, "fields.invoice_number", "unique invoice", num)
                duplicates.add(doc.doc_id)
            if num:
                seen_numbers.add(nkey)
            if signature[0] and doc.rows:
                seen_content.add(ckey)

    ordered = {}
    delivered = defaultdict(lambda: ZERO)
    invoiced = defaultdict(lambda: ZERO)
    incomplete_delivery = set()
    over_delivered = set()
    over_invoiced = set()
    for p in po.rows:
        q = quantity(p.quantity, p.unit)
        if q:
            ordered[p.row] = q
    # Process deliveries before invoices regardless of input order.
    for doc in sorted(
        documents,
        key=lambda d: ({"purchase_order": 0, "delivery_record": 1, "invoice": 2}[d.kind], d.doc_id),
    ):
        fields = doc.fields
        vendor = key(fields.get("vendor_name", ""))
        if not vendor or not vendors:
            uncertain(doc, "fields.vendor_name", "missing vendor")
        elif vendor not in vendors:
            if (
                vendor_aliases
                or vendor.isascii() == key(po.fields.get("vendor_name", "")).isascii()
            ):
                add(
                    "vendor_mismatch",
                    doc,
                    "fields.vendor_name",
                    ", ".join(sorted(vendors)),
                    fields.get("vendor_name"),
                )
            else:
                uncertain(doc, "fields.vendor_name", "unverified cross-script vendor")
        if doc.kind != "delivery_record":
            actual = key(fields.get("currency", ""))
            if not actual or not currency:
                uncertain(doc, "fields.currency", "missing currency")
            elif actual != currency:
                add(
                    "currency_mismatch",
                    doc,
                    "fields.currency",
                    po.fields.get("currency"),
                    fields.get("currency"),
                )
        if doc.kind != "purchase_order":
            ref = normalise_identifier(fields.get("po_number", ""))
            if not po_number or not ref:
                uncertain(doc, "fields.po_number", "missing PO reference")
            elif ref != po_number:
                add("invalid_po_reference", doc, "fields.po_number", po_number, ref)
        if doc.kind == "invoice":
            try:
                if date.fromisoformat(fields["invoice_date"]) < date.fromisoformat(
                    po.fields["po_date"]
                ):
                    add(
                        "invoice_before_po",
                        doc,
                        "fields.invoice_date",
                        po.fields["po_date"],
                        fields["invoice_date"],
                    )
            except (KeyError, ValueError):
                uncertain(doc, "fields.invoice_date", "missing or invalid date")
        for row in doc.rows:
            qtext = row.quantity_delivered if doc.kind == "delivery_record" else row.quantity
            q, price, total = number(qtext), number(row.unit_price), number(row.line_total)
            if doc.kind != "delivery_record":
                check_number(
                    doc,
                    location(row, "line_total"),
                    q * price if q is not None and price is not None else None,
                    total,
                    tol.line_amount,
                    "line_total_error",
                )
            if doc.kind == "purchase_order":
                continue
            matches = row_matches(row, po.rows, tol)
            if not matches:
                if row.allocations:
                    uncertain(doc, location(row, "quantity"), "invalid merged allocation")
                    if doc.kind == "delivery_record":
                        incomplete_delivery.update(p.row for p in po.rows)
                    continue
                # A different SKU on a translated description may be a conflict,
                # not a new item. Require comparable descriptions and distinct SKUs.
                distinct = bool(
                    row.description
                    and po.rows
                    and all(
                        p.description
                        and key(p.description) != key(row.description)
                        and row.sku
                        and p.sku
                        and script(row.description) is not None
                        and script(row.description) == script(p.description)
                        and normalise_identifier(p.sku).casefold()
                        != normalise_identifier(row.sku).casefold()
                        for p in po.rows
                    )
                )
                if distinct and doc.kind == "invoice":
                    add(
                        "item_not_on_po",
                        doc,
                        location(row, "description"),
                        "PO item",
                        row.description,
                    )
                else:
                    uncertain(doc, location(row, "description"), "unresolved line match")
                    if doc.kind == "invoice":
                        result.review_rules.add(
                            ("item_not_on_po", doc.doc_id, location(row, "description"))
                        )
                        result.review_rules.add(
                            (
                                "qty_invoiced_exceeds_delivered",
                                doc.doc_id,
                                location(row, "quantity"),
                            )
                        )
                    else:
                        result.review_rules.add(
                            (
                                "qty_delivered_exceeds_ordered",
                                doc.doc_id,
                                location(row, "quantity_delivered"),
                            )
                        )
                    if row.sku:
                        result.review_rules.add(("sku_conflict", doc.doc_id, location(row, "sku")))
                    if doc.kind == "invoice":
                        result.review_rules.add(
                            ("price_differs_from_po", doc.doc_id, location(row, "unit_price"))
                        )
                if doc.kind == "delivery_record":
                    # Only plausible candidates have unknown delivered totals.
                    plausible = [
                        p
                        for p in po.rows
                        if not row.sku
                        or not p.sku
                        or key(p.sku) == key(row.sku)
                        or key(p.description) == key(row.description)
                    ]
                    incomplete_delivery.update(p.row for p in plausible)
                continue
            for p, basis, allocation in matches:
                result.links.append(Link(doc.doc_id, row.row, p.row, basis))
                if (
                    doc.kind == "invoice"
                    and sum(
                        any(
                            link_p.row == p.row for link_p, _, _ in row_matches(other, po.rows, tol)
                        )
                        for other in doc.rows
                    )
                    > 1
                ):
                    # A repeated item may be a legitimate split or an extra
                    # copy. The visible fields do not establish its origin.
                    uncertain(
                        doc,
                        location(row, "description"),
                        "split or extra item requires review",
                        "item_not_on_po",
                    )
                if row.sku and not p.sku:
                    uncertain(
                        doc,
                        location(row, "sku"),
                        "PO SKU unavailable for comparison",
                        "sku_conflict",
                    )
                if row.sku and p.sku and key(row.sku) != key(p.sku):
                    add("sku_conflict", doc, location(row, "sku"), p.sku, row.sku)
                if doc.kind == "invoice" and allocation is None:
                    expected_price = unit_price(p.unit_price, p.unit)
                    actual_price = unit_price(row.unit_price, row.unit)
                    if expected_price and actual_price and expected_price[0] == actual_price[0]:
                        check_number(
                            doc,
                            location(row, "unit_price"),
                            expected_price[1],
                            actual_price[1],
                            tol.unit_price,
                            "price_differs_from_po",
                        )
                    else:
                        uncertain(
                            doc,
                            location(row, "unit_price"),
                            "incompatible or missing price unit",
                            "price_differs_from_po",
                        )
                normalized = quantity(allocation if allocation is not None else qtext, row.unit)
                target = ordered.get(p.row)
                if not normalized or not target or normalized[0] != target[0]:
                    uncertain(
                        doc,
                        location(
                            row,
                            "quantity_delivered" if doc.kind == "delivery_record" else "quantity",
                        ),
                        "missing or incompatible units",
                        "qty_delivered_exceeds_ordered"
                        if doc.kind == "delivery_record"
                        else "qty_invoiced_exceeds_delivered",
                    )
                    if doc.kind == "delivery_record":
                        incomplete_delivery.add(p.row)
                    continue
                amount = normalized[1]
                if doc.kind == "delivery_record":
                    delivered[p.row] += amount
                    if delivered[p.row] - target[1] > tol.quantity and p.row not in over_delivered:
                        over_delivered.add(p.row)
                        add(
                            "qty_delivered_exceeds_ordered",
                            doc,
                            location(row, "quantity_delivered"),
                            target[1],
                            delivered[p.row],
                        )
                elif doc.doc_id not in duplicates:
                    invoiced[p.row] += amount
                    if p.row in incomplete_delivery:
                        uncertain(
                            doc,
                            location(row, "quantity"),
                            "incomplete delivery evidence",
                            "qty_invoiced_exceeds_delivered",
                        )
                    elif (
                        invoiced[p.row] - delivered[p.row] > tol.quantity
                        and p.row not in over_invoiced
                    ):
                        over_invoiced.add(p.row)
                        add(
                            "qty_invoiced_exceeds_delivered",
                            doc,
                            location(row, "quantity"),
                            delivered[p.row],
                            invoiced[p.row],
                        )
        if doc.kind == "invoice":
            totals = [number(r.line_total) for r in doc.rows]
            subtotal, tax, grand = (
                number(fields.get(k)) for k in ("subtotal", "tax_total", "total")
            )
            expected = sum(totals, ZERO) if all(t is not None for t in totals) else None
            allowance = tol.document_sum_per_line * len(doc.rows)
            check_number(doc, "fields.subtotal", expected, subtotal, allowance, "subtotal_error")
            rates = [number(r.tax_rate) for r in doc.rows]
            tax_expected = (
                sum((t * r / 100 for t, r in zip(totals, rates, strict=True)), ZERO)
                if all(t is not None and r is not None for t, r in zip(totals, rates, strict=True))
                else None
            )
            if tax_expected is not None:
                check_number(doc, "fields.tax_total", tax_expected, tax, allowance, "tax_error")
            else:
                uncertain(doc, "fields.tax_total", "missing tax rate or line total", "tax_error")
            check_number(
                doc,
                "fields.total",
                subtotal + tax if subtotal is not None and tax is not None else None,
                grand,
                allowance,
                "grand_total_error",
            )
    return result

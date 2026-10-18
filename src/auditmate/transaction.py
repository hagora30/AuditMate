from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from auditmate.annotation import DocType


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


DiscrepancyType = Literal[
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
]

LegitimateType = Literal[
    "partial_delivery",
    "multi_shipment",
    "partial_invoicing",
    "rounding_within_tolerance",
    "unit_conversion",
    "vendor_script_variant",
    "description_variant",
    "split_line",
    "merged_line",
]

_ANY = frozenset({"invoice", "purchase_order", "delivery_record"})

# Document types a discrepancy may be injected into.
DISCREPANCY_DOCUMENT_TYPES: dict[str, frozenset[str]] = {
    "qty_invoiced_exceeds_delivered": frozenset({"invoice"}),
    "qty_delivered_exceeds_ordered": frozenset({"delivery_record"}),
    "price_differs_from_po": frozenset({"invoice"}),
    "line_total_error": frozenset({"invoice", "purchase_order"}),
    "subtotal_error": frozenset({"invoice"}),
    "tax_error": frozenset({"invoice"}),
    "grand_total_error": frozenset({"invoice"}),
    "duplicate_invoice": frozenset({"invoice"}),
    "item_not_on_po": frozenset({"invoice"}),
    "vendor_mismatch": _ANY,
    "currency_mismatch": _ANY,
    "invalid_po_reference": frozenset({"invoice", "delivery_record"}),
    "invoice_before_po": frozenset({"invoice"}),
    "sku_conflict": frozenset({"invoice", "delivery_record"}),
}


def _require_decimal(*values: object) -> None:
    for value in values:
        if not isinstance(value, Decimal):
            raise TypeError(f"financial comparison needs Decimal, got {type(value).__name__}")


class Tolerances(_Strict):
    """Comparison tolerances. A difference equal to the tolerance is within it."""

    line_amount: Decimal = Field(default=Decimal("0.01"), ge=0)
    document_sum_per_line: Decimal = Field(default=Decimal("0.01"), ge=0)
    unit_price: Decimal = Field(default=Decimal("0.01"), ge=0)
    quantity: Decimal = Field(default=Decimal("0"), ge=0)

    def line_amount_ok(self, a: Decimal, b: Decimal) -> bool:
        _require_decimal(a, b)
        return abs(a - b) <= self.line_amount

    def document_sum_ok(self, a: Decimal, b: Decimal, line_count: int) -> bool:
        _require_decimal(a, b)
        return abs(a - b) <= self.document_sum_per_line * line_count

    def unit_price_ok(self, a: Decimal, b: Decimal) -> bool:
        _require_decimal(a, b)
        return abs(a - b) <= self.unit_price

    def quantity_ok(self, a: Decimal, b: Decimal) -> bool:
        _require_decimal(a, b)
        return abs(a - b) <= self.quantity


class DocumentRef(_Strict):
    doc_id: str = Field(min_length=1)
    doc_type: DocType


class Vendor(_Strict):
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class ItemTruth(_Strict):
    """True state of one item, before any discrepancy is injected."""

    description: str = Field(min_length=1)
    sku: str | None = None
    unit: str = Field(min_length=1)
    origin: Literal["ordered", "unordered"]
    unit_price: Decimal
    ordered_quantity: Decimal | None = None
    delivered: dict[str, Decimal] = Field(default_factory=dict)
    invoiced: dict[str, Decimal] = Field(default_factory=dict)


class Discrepancy(_Strict):
    id: str = Field(min_length=1)
    type: DiscrepancyType
    document: str = Field(min_length=1)
    # "fields.<name>" or "line_items[<row>].cells.<column>", as in validator issue paths.
    location: str = Field(min_length=1)
    item_key: str | None = None
    true_value: str
    document_value: str
    compound: bool = False


class LegitimateDifference(_Strict):
    type: LegitimateType
    documents: list[str] = Field(min_length=1)
    item_key: str | None = None


class Transaction(_Strict):
    transaction_id: str = Field(min_length=1)
    benchmark_version: str = Field(min_length=1)
    seed: int | None = None
    documents: list[DocumentRef]
    vendor: Vendor
    currency: str = Field(min_length=3, max_length=3)
    items: dict[str, ItemTruth]
    tolerances: Tolerances = Field(default_factory=Tolerances)
    clean: bool
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    legitimate_differences: list[LegitimateDifference] = Field(default_factory=list)


TransactionClass = Literal["clean", "legitimate_only", "discrepancy"]


def transaction_class(txn: Transaction) -> TransactionClass:
    """Composition class derived from the records, never from the ``clean`` flag."""
    if txn.discrepancies:
        return "discrepancy"
    if txn.legitimate_differences:
        return "legitimate_only"
    return "clean"

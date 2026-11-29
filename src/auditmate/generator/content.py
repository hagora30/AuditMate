from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from auditmate.text_norm import DateFormat, NumberFormat

Language = Literal["ar", "en"]
GeneratedDocType = Literal["invoice", "purchase_order", "delivery_record"]
CENT = Decimal("0.01")


def money(value: Decimal) -> Decimal:
    """Quantise to two decimal places, rounding half up."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def line_total(quantity: Decimal, unit_price: Decimal) -> Decimal:
    return money(quantity * unit_price)


def compute_totals(
    line_totals: Iterable[Decimal], tax_rate: Decimal
) -> tuple[Decimal, Decimal, Decimal]:
    """Return ``(subtotal, tax_total, total)`` for already rounded line totals."""
    subtotal = sum(line_totals, Decimal("0.00"))
    tax_total = money(subtotal * tax_rate / Decimal(100))
    return subtotal, tax_total, subtotal + tax_total


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Party(_Strict):
    name: str = Field(min_length=1)
    address: str = Field(min_length=1)
    language: Language


class DocLine(_Strict):
    item_keys: list[str] = Field(min_length=1)
    description: str = Field(min_length=1)
    description_language: Language | None = None
    sku: str | None = None
    unit: str = Field(min_length=1)
    quantity: Decimal | None = None
    quantity_delivered: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None
    tax_rate: Decimal | None = None


class DocumentContent(_Strict):
    doc_id: str = Field(min_length=1)
    doc_type: GeneratedDocType
    transaction_id: str = Field(min_length=1)
    label_language: Language
    digit_script: Literal["western", "arabic-indic", "mixed"]
    number_format: NumberFormat
    date_format: DateFormat
    currency: str = Field(min_length=3, max_length=3)
    vendor: Party
    buyer: Party
    number: str = Field(min_length=1)
    date: dt.date
    po_number: str | None = None
    invoice_number: str | None = None
    due_date: dt.date | None = None
    requested_delivery_date: dt.date | None = None
    lines: list[DocLine] = Field(min_length=1)
    subtotal: Decimal | None = None
    tax_total: Decimal | None = None
    total: Decimal | None = None

    @property
    def language_config(self) -> Literal["ar", "en", "mixed-content"]:
        languages = {self.label_language, self.vendor.language, self.buyer.language}
        return next(iter(languages)) if len(languages) == 1 else "mixed-content"

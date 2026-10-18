"""Data contract for extracted invoices.

This schema checks types only. It deliberately does not enforce arithmetic
(quantity x unit_price = line_total, etc.): extracted values may be wrong, and
detecting that is the job of the reconciliation engine.
"""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: Decimal
    unit_price: Decimal
    line_total: Decimal
    unit: str | None = None
    sku: str | None = None
    tax_rate: Decimal | None = None


class Invoice(BaseModel):
    invoice_number: str
    invoice_date: date
    due_date: date | None = None
    po_number: str | None = None
    vendor_name: str
    vendor_address: str | None = None
    buyer_name: str | None = None
    buyer_address: str | None = None
    currency: str = Field(min_length=3, max_length=3)
    subtotal: Decimal
    tax_total: Decimal | None = None
    total: Decimal
    line_items: list[LineItem]

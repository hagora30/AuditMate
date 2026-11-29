from decimal import Decimal

import pytest
from pydantic import ValidationError

from auditmate.schema import Invoice

VALID = {
    "invoice_number": "INV-001",
    "invoice_date": "2026-03-01",
    "vendor_name": "Acme Ltd",
    "currency": "EGP",
    "subtotal": "100.00",
    "total": "114.00",
    "line_items": [
        {"description": "Widget", "quantity": "2", "unit_price": "50.00", "line_total": "100.00"}
    ],
}


def test_valid_invoice_parses_with_decimal_money():
    inv = Invoice(**VALID)
    assert inv.total == Decimal("114.00")
    assert inv.line_items[0].quantity == Decimal("2")


def test_bad_currency_is_rejected():
    with pytest.raises(ValidationError):
        Invoice(**{**VALID, "currency": "EG"})


def test_wrong_arithmetic_is_still_valid_schema():
    # Extraction errors must be representable; reconciliation catches them later.
    wrong = {**VALID, "total": "999.00"}
    assert Invoice(**wrong).total == Decimal("999.00")

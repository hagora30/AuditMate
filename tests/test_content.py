import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from auditmate.generator.content import (
    DocLine,
    DocumentContent,
    Party,
    compute_totals,
    line_total,
    money,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.004", "0.00"),
        ("0.005", "0.01"),  # half up
        ("1.005", "1.01"),
        ("2.675", "2.68"),
        ("0.125", "0.13"),  # banker's rounding would give 0.12
        ("2.665", "2.67"),
        ("10", "10.00"),
        ("0.994", "0.99"),
    ],
)
def test_money_rounds_half_up(value, expected):
    assert money(Decimal(value)) == Decimal(expected)


def test_money_keeps_two_decimal_places():
    assert str(money(Decimal("3"))) == "3.00"
    assert money(Decimal("1.2")).as_tuple().exponent == -2


def test_line_total_rounds_each_line_once():
    assert line_total(Decimal("3"), Decimal("0.335")) == Decimal("1.01")
    assert line_total(Decimal("16.6"), Decimal("1.63")) == Decimal("27.06")


def test_totals_use_the_documented_rules():
    subtotal, tax, total = compute_totals([Decimal("10.25"), Decimal("20.50")], Decimal("14"))
    assert (subtotal, tax, total) == (Decimal("30.75"), Decimal("4.31"), Decimal("35.06"))


def test_tax_is_computed_once_on_the_subtotal_not_per_line():
    lines = [Decimal("0.05")] * 20
    subtotal, tax, _ = compute_totals(lines, Decimal("14"))
    assert subtotal == Decimal("1.00") and tax == Decimal("0.14")
    per_line = sum(money(x * Decimal("14") / 100) for x in lines)
    assert per_line == Decimal("0.20") != tax  # per-line rounding would differ


@pytest.mark.parametrize(
    ("rate", "expected_tax"),
    [("0", "0.00"), ("5", "5.00"), ("14", "14.00"), ("14.5", "14.50"), ("100", "100.00")],
)
def test_tax_rate_is_a_percentage_figure(rate, expected_tax):
    assert compute_totals([Decimal("100.00")], Decimal(rate))[1] == Decimal(expected_tax)


def test_empty_document_has_zero_totals():
    assert compute_totals([], Decimal("14")) == (Decimal("0.00"), Decimal("0.00"), Decimal("0.00"))


def party(language):
    return Party(name="x", address="y", language=language)


def document(**changes):
    data = {
        "doc_id": "inv_1",
        "doc_type": "invoice",
        "transaction_id": "txn_1",
        "label_language": "ar",
        "digit_script": "western",
        "number_format": "dot_decimal",
        "date_format": "dmy",
        "currency": "EGP",
        "vendor": party("ar"),
        "buyer": party("ar"),
        "number": "INV-1",
        "date": dt.date(2026, 3, 1),
        "lines": [DocLine(item_keys=["item_01"], description="d", unit="u")],
    }
    data.update(changes)
    return DocumentContent(**data)


def test_language_config_is_derived_from_labels_and_parties():
    assert document().language_config == "ar"
    en = document(label_language="en", vendor=party("en"), buyer=party("en"))
    assert en.language_config == "en"
    assert document(label_language="en").language_config == "mixed-content"
    assert document(vendor=party("en")).language_config == "mixed-content"


def test_receipts_are_not_generated_documents():
    with pytest.raises(ValidationError):
        document(doc_type="receipt")


def test_document_needs_at_least_one_line_and_a_three_letter_currency():
    with pytest.raises(ValidationError):
        document(lines=[])
    with pytest.raises(ValidationError):
        document(currency="EG")


def test_unknown_fields_and_formats_are_rejected():
    with pytest.raises(ValidationError):
        document(surprise=1)
    with pytest.raises(ValidationError):
        document(number_format="swiss")
    with pytest.raises(ValidationError):
        document(date_format="mdy-ish")

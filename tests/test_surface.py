import datetime as dt
import random
from decimal import Decimal

import pytest

from auditmate.generator.surface import (
    SurfaceStyle,
    canonical_amount,
    canonical_quantity,
    format_amount,
    format_currency,
    format_date,
    format_identifier,
    format_number,
    format_percent,
    format_quantity,
    word_script,
)
from auditmate.text_norm import currency_code
from auditmate.validator import compare_values

DIGITS = ("western", "arabic-indic", "mixed")
NUMBERS = ("dot_decimal", "comma_decimal", "arabic_marks")
DATES = ("dmy", "ymd", "textual")


def style(digits="western", number="dot_decimal", date="dmy", language="en", group=1.0):
    return SurfaceStyle(digits, number, date, language, group_thousands_probability=group)


def rng(seed=0):
    return random.Random(seed)


# ----------------------------------------------------------------- known outputs


@pytest.mark.parametrize(
    ("number", "digits", "expected"),
    [
        ("dot_decimal", "western", "1,234,567.50"),
        ("comma_decimal", "western", "1.234.567,50"),
        ("arabic_marks", "arabic-indic", "١٬٢٣٤٬٥٦٧٫٥٠"),
        ("arabic_marks", "western", "1٬234٬567٫50"),
        ("dot_decimal", "arabic-indic", "١,٢٣٤,٥٦٧.٥٠"),
    ],
)
def test_amount_surfaces(number, digits, expected):
    assert format_amount(Decimal("1234567.50"), style(digits, number), rng()) == expected


def test_grouping_is_applied_only_from_four_integer_digits_and_when_chosen():
    assert format_amount(Decimal("999.50"), style(group=1.0), rng()) == "999.50"
    assert format_amount(Decimal("1000.00"), style(group=1.0), rng()) == "1,000.00"
    assert format_amount(Decimal("1000.00"), style(group=0.0), rng()) == "1000.00"


def test_thousands_without_decimals_keep_the_grouping_mark():
    # '.' is the thousands mark under comma_decimal; it must not be mistaken for a decimal mark.
    assert format_number(Decimal("1250"), style(number="comma_decimal"), rng()) == "1.250"
    assert format_number(Decimal("1250"), style(number="dot_decimal"), rng()) == "1,250"


def test_quantities_and_percentages():
    assert format_quantity(Decimal("12"), style(), rng()) == "12"
    assert format_quantity(Decimal("16.6"), style(), rng()) == "16.6"
    assert format_quantity(Decimal("16.6"), style(number="comma_decimal"), rng()) == "16,6"
    assert format_quantity(Decimal("1500"), style(), rng()) == "1500"
    assert format_percent(Decimal("14"), style(), rng()) == "14%"
    assert format_percent(Decimal("14"), style("arabic-indic", "arabic_marks"), rng()) == "١٤٪"
    assert format_percent(Decimal("14.5"), style(number="comma_decimal"), rng()) == "14,5%"


def test_dates_in_each_format():
    d = dt.date(2026, 3, 3)
    assert format_date(d, style(date="dmy"), rng()) in {"03/03/2026", "03-03-2026", "03.03.2026"}
    assert format_date(d, style(date="ymd"), rng()) in {"2026-03-03", "2026/03/03"}
    assert format_date(d, style(date="textual", language="en"), rng()) == "3 March 2026"
    assert (
        format_date(d, style("arabic-indic", date="textual", language="ar"), rng()) == "٣ مارس ٢٠٢٦"
    )
    assert (
        format_date(d, style("arabic-indic", date="dmy"), rng(3)).translate(
            str.maketrans("/-.", "///")
        )
        == "٠٣/٠٣/٢٠٢٦"
    )


def test_identifiers_convert_digits_but_not_letters():
    assert format_identifier("INV-2026-00002", style("arabic-indic"), rng()) == "INV-٢٠٢٦-٠٠٠٠٢"
    assert format_identifier("INV-2026-00002", style("western"), rng()) == "INV-2026-00002"


def test_mixed_digit_script_uses_both_scripts_across_values():
    outputs = {format_identifier("A-123", style("mixed"), rng(i)) for i in range(40)}
    assert outputs == {"A-123", "A-١٢٣"}


def test_currency_tokens_follow_the_language():
    assert {format_currency("EGP", style(language="en"), rng(i)) for i in range(40)} == {
        "EGP",
        "E£",
    }
    ar = {format_currency("EGP", style(language="ar"), rng(i)) for i in range(80)}
    assert ar == {"جنيه مصري", "ج.م", "EGP"}


def test_canonical_forms():
    assert canonical_amount(Decimal("350")) == "350.00"
    assert canonical_amount(Decimal("0.5")) == "0.50"
    assert canonical_quantity(Decimal("10")) == "10"
    assert canonical_quantity(Decimal("1E+1")) == "10"
    assert canonical_quantity(Decimal("16.60")) == "16.6"


def test_unsupported_date_format_is_refused():
    with pytest.raises(ValueError):
        format_date(dt.date(2026, 3, 3), style(date="mdy"), rng())


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("ورق", "ar"),
        ("ج.م", "ar"),
        ("Al", "latin"),
        ("A4", "latin"),
        ("٣٥٠٫٠٠", "digits"),
        ("350.00", "digits"),
        ("ورقA4", "mixed"),
        ("14%", "digits"),
        ("١٤٪", "digits"),
    ],
)
def test_word_script(text, script):
    assert word_script(text) == script


# ---------------------------------------------------------------- round trips

AMOUNTS = [
    "0.01",
    "0.50",
    "9.99",
    "100.00",
    "999.99",
    "1000.00",
    "1250.50",
    "35000.00",
    "1234567.89",
]
QUANTITIES = ["1", "2", "10", "16.6", "0.5", "40.0", "250", "1500"]
RATES = ["0", "5", "14", "14.5", "100"]


@pytest.mark.parametrize("digits", DIGITS)
@pytest.mark.parametrize("number", NUMBERS)
def test_every_amount_reads_back_to_its_canonical_value(digits, number):
    for seed in range(15):
        st = style(digits, number, group=0.5)
        r = rng(seed)
        for text in AMOUNTS:
            value = Decimal(text)
            surface = format_amount(value, st, r)
            assert "  " not in surface and surface.strip() == surface
            assert (
                compare_values("amount", canonical_amount(value), surface, number_format=number)
                == "match"
            ), surface


@pytest.mark.parametrize("digits", DIGITS)
@pytest.mark.parametrize("number", NUMBERS)
def test_every_quantity_and_rate_reads_back(digits, number):
    for seed in range(15):
        st = style(digits, number)
        r = rng(seed)
        for text in QUANTITIES:
            surface = format_quantity(Decimal(text), st, r)
            canonical = canonical_quantity(Decimal(text))
            assert (
                compare_values("quantity", canonical, surface, number_format=number) == "match"
            ), surface
        for text in RATES:
            surface = format_percent(Decimal(text), st, r)
            canonical = canonical_quantity(Decimal(text))
            assert compare_values("rate", canonical, surface, number_format=number) == "match", (
                surface
            )


@pytest.mark.parametrize("digits", DIGITS)
@pytest.mark.parametrize("date_format", DATES)
@pytest.mark.parametrize("language", ["ar", "en"])
def test_every_date_reads_back_to_its_canonical_value(digits, date_format, language):
    start = dt.date(2025, 12, 28)
    for seed in range(6):
        st = style(digits, date=date_format, language=language)
        r = rng(seed)
        for offset in range(0, 400, 7):
            value = start + dt.timedelta(days=offset)
            surface = format_date(value, st, r)
            assert (
                compare_values("date", value.isoformat(), surface, date_format=date_format)
                == "match"
            ), surface


@pytest.mark.parametrize("digits", DIGITS)
def test_identifiers_and_currencies_read_back(digits):
    for seed in range(20):
        st = style(digits, language="ar" if seed % 2 else "en")
        r = rng(seed)
        for ident in ["INV-2026-00002", "PO-2026-00123", "DN-2026-00007-2", "G00012", "STA-25-1"]:
            assert compare_values("identifier", ident, format_identifier(ident, st, r)) == "match"
        for code in ["EGP", "USD", "EUR", "SAR", "AED"]:
            surface = format_currency(code, st, r)
            assert currency_code(surface) == code, surface

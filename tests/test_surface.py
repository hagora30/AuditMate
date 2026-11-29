import datetime as dt
import random
from decimal import Decimal

import pytest

from auditmate.generator.surface import (
    SurfaceStyle,
    canonical_amount,
    canonical_quantity,
    document_groups_thousands,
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


# ------------------------------------------------------ one grouping decision per document

SEPARATOR = {"dot_decimal": ",", "comma_decimal": ".", "arabic_marks": "\u066c"}


def fixed_style(group_thousands, digits="western", number="dot_decimal", probability=0.7):
    return SurfaceStyle(
        digits, number, "dmy", "en",
        group_thousands_probability=probability, group_thousands=group_thousands,
    )  # fmt: skip


def test_grouping_stays_a_per_number_decision_when_nothing_is_fixed():
    assert SurfaceStyle("western", "dot_decimal", "dmy", "en").group_thousands is None
    outputs = {format_amount(Decimal("12345.00"), style(group=0.5), rng(i)) for i in range(60)}
    assert outputs == {"12,345.00", "12345.00"}


@pytest.mark.parametrize(
    ("fixed", "probability", "expected"), [(True, 0.0, "12,345.00"), (False, 1.0, "12345.00")]
)
def test_a_fixed_decision_overrides_the_probability(fixed, probability, expected):
    st = fixed_style(fixed, probability=probability)
    assert {format_amount(Decimal("12345.00"), st, rng(i)) for i in range(40)} == {expected}


def test_a_fixed_decision_draws_nothing_from_the_random_stream():
    fixed, r = fixed_style(True), rng(5)
    before = r.getstate()
    format_amount(Decimal("12345.00"), fixed, r)
    assert r.getstate() == before
    free = rng(5)
    format_amount(Decimal("12345.00"), style(group=0.5), free)
    assert free.getstate() != before


@pytest.mark.parametrize("fixed", [True, False])
def test_a_fixed_decision_never_touches_small_amounts_quantities_or_percentages(fixed):
    st = fixed_style(fixed)
    assert format_amount(Decimal("999.50"), st, rng()) == "999.50"
    assert format_quantity(Decimal("1500"), st, rng()) == "1500"
    assert format_percent(Decimal("14"), st, rng()) == "14%"


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("digits", DIGITS)
@pytest.mark.parametrize("number", NUMBERS)
def test_every_amount_follows_a_fixed_decision_and_still_reads_back(fixed, digits, number):
    st = fixed_style(fixed, digits, number)
    r = rng(1)
    for text in AMOUNTS:
        value = Decimal(text)
        surface = format_amount(value, st, r)
        assert (
            compare_values("amount", canonical_amount(value), surface, number_format=number)
            == "match"
        )
        if value >= 1000:
            assert (SEPARATOR[number] in surface) == fixed, surface


def test_the_document_decision_is_deterministic_and_depends_on_seed_and_document():
    ids = [f"inv_{i}" for i in range(200)]
    first = [document_groups_thousands(7, i, 0.7) for i in ids]
    assert first == [document_groups_thousands(7, i, 0.7) for i in ids]
    assert first != [document_groups_thousands(8, i, 0.7) for i in ids]
    assert first != [document_groups_thousands(7, i + "x", 0.7) for i in ids]


def test_the_document_decision_follows_the_probability():
    n = 6000
    grouped = sum(document_groups_thousands(3, f"doc{i}", 0.7) for i in range(n)) / n
    assert grouped == pytest.approx(0.7, abs=0.03)
    assert not any(document_groups_thousands(1, f"d{i}", 0.0) for i in range(500))
    assert all(document_groups_thousands(1, f"d{i}", 1.0) for i in range(500))


def test_pinned_document_decisions_guard_the_hash():
    decisions = [document_groups_thousands(2026, f"inv_d{i:06d}", 0.7) for i in range(8)]
    assert decisions == [True, True, False, True, True, False, True, True]

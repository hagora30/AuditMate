from datetime import date
from decimal import Decimal

import pytest

from auditmate.text_norm import (
    amount_candidates,
    currency_code,
    date_candidates,
    normalise_identifier,
    normalise_text,
    rate_candidates,
    to_western_digits,
)


def test_arabic_indic_digits_become_western():
    assert to_western_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"


def test_mixed_digit_scripts_are_converted_together():
    assert to_western_digits("INV-٢٠٢٦-0123") == "INV-2026-0123"


def test_tatweel_is_removed():
    assert normalise_text("مــرحبـا") == "مرحبا"


def test_bidi_control_characters_are_removed():
    assert normalise_text("\u200fمرحبا\u200e") == "مرحبا"


def test_presentation_forms_are_folded_to_base_letters():
    # U+FEE1 is the isolated presentation form of MEEM; NFKC maps it to U+0645.
    assert normalise_text("\ufee1") == "\u0645"


def test_whitespace_including_nbsp_is_collapsed():
    assert normalise_text("  شركة\u00a0\u00a0النور   للتجارة ") == "شركة النور للتجارة"


def test_normalisation_does_not_alter_latin_case():
    assert normalise_text("Acme  LTD") == "Acme LTD"


def test_identifier_normalisation_converts_digits_and_removes_whitespace():
    assert normalise_identifier("INV - ٢٠٢٦ - ٠١٢٣") == normalise_identifier("INV-2026-0123")


def test_identifier_comparison_is_case_sensitive():
    assert normalise_identifier("inv-1") != normalise_identifier("INV-1")


# ------------------------------------------------------------------- amounts


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("350.00", {Decimal("350.00")}),
        ("٣٥٠٫٠٠", {Decimal("350.00")}),
        ("١٬٢٥٠٫٥٠", {Decimal("1250.50")}),
        ("١٬٢٥٠", {Decimal("1250")}),
        ("1,250.50", {Decimal("1250.50")}),
        ("1.250,50", {Decimal("1250.50")}),
        ("-12.5", {Decimal("-12.5")}),
        ("2", {Decimal("2")}),
    ],
)
def test_unambiguous_amounts(surface, expected):
    assert amount_candidates(surface) == expected


def test_single_separator_with_three_digits_is_ambiguous():
    assert amount_candidates("1,250") == {Decimal("1250"), Decimal("1.250")}


@pytest.mark.parametrize("surface", ["12a", "", "1,2,3", "٣٥٠٫٠٠٫٠٠", "1..5", "abc"])
def test_malformed_amounts_have_no_candidates(surface):
    assert amount_candidates(surface) == set()


@pytest.mark.parametrize(
    "surface", ["350.00 EGP", "EGP 350.00", "ج.م ٣٥٠٫٠٠", "٣٥٠٫٠٠ ج.م", "$350.00", "350.00 جنيه"]
)
def test_currency_tokens_at_either_end_are_ignored(surface):
    assert amount_candidates(surface) == {Decimal("350.00")}


def test_currency_token_inside_the_number_is_not_ignored():
    assert amount_candidates("3EGP50") == set()


def test_rates_accept_western_and_arabic_percent_signs():
    assert rate_candidates("14%") == {Decimal("14")}
    assert rate_candidates("٪١٤") == {Decimal("14")}
    assert rate_candidates("١٤٫٥ ٪") == {Decimal("14.5")}


@pytest.mark.parametrize(
    ("surface", "iso"),
    [
        ("ج.م", "EGP"),
        ("جنيه مصري", "EGP"),
        ("egp", "EGP"),
        ("$", "USD"),
        ("€", "EUR"),
        ("ر.س", "SAR"),
    ],
)
def test_currency_codes(surface, iso):
    assert currency_code(surface) == iso


def test_unknown_currency_is_none():
    assert currency_code("xyz") is None


@pytest.mark.parametrize(
    "surface",
    ["03/03/2026", "٠٣/٠٣/٢٠٢٦", "2026-03-03", "03.03.2026", "3 March 2026", "٣ مارس ٢٠٢٦"],
)
def test_date_formats_resolve_to_the_same_day(surface):
    assert date_candidates(surface) == {date(2026, 3, 3)}


def test_undeclared_numeric_date_keeps_both_readings():
    assert date_candidates("03/04/2026") == {date(2026, 4, 3), date(2026, 3, 4)}


def test_declared_numeric_date_formats_pick_one_reading():
    assert date_candidates("03/04/2026", "dmy") == {date(2026, 4, 3)}
    assert date_candidates("03/04/2026", "mdy") == {date(2026, 3, 4)}


def test_declared_format_rejects_other_shapes():
    assert date_candidates("2026-03-03", "dmy") == set()
    assert date_candidates("03/03/2026", "ymd") == set()
    assert date_candidates("03/03/2026", "textual") == set()
    assert date_candidates("3 March 2026", "dmy") == set()
    assert date_candidates("3 March 2026", "textual") == {date(2026, 3, 3)}
    assert date_candidates("2026-03-03", "ymd") == {date(2026, 3, 3)}


def test_impossible_dates_have_no_candidates():
    assert date_candidates("31/02/2026") == set()


def test_unknown_month_name_has_no_candidates():
    assert date_candidates("3 Smarch 2026") == set()


def test_arabic_month_name_variants():
    assert date_candidates("١٥ أبريل ٢٠٢٦") == {date(2026, 4, 15)}
    assert date_candidates("١٥ ابريل ٢٠٢٦") == {date(2026, 4, 15)}


def test_only_arabic_indic_and_western_digits_are_accepted():
    # Persian digits (U+06F0..U+06F9) are outside the specification.
    assert amount_candidates("۱۲") == set()
    assert date_candidates("۰۳/۰۳/۲۰۲۶") == set()


def test_declared_dot_decimal_reads_comma_as_thousands():
    assert amount_candidates("1,250", "dot_decimal") == {Decimal("1250")}
    assert amount_candidates("1,250.50", "dot_decimal") == {Decimal("1250.50")}
    assert amount_candidates("1.250,50", "dot_decimal") == set()


def test_declared_comma_decimal_reads_comma_as_decimal():
    assert amount_candidates("1,250", "comma_decimal") == {Decimal("1.250")}
    assert amount_candidates("1.250,50", "comma_decimal") == {Decimal("1250.50")}
    assert amount_candidates("1,250.50", "comma_decimal") == set()


def test_declared_arabic_marks_accept_only_arabic_separators():
    assert amount_candidates("١٬٢٥٠٫٥٠", "arabic_marks") == {Decimal("1250.50")}
    assert amount_candidates("٣٥٠", "arabic_marks") == {Decimal("350")}
    assert amount_candidates("350.00", "arabic_marks") == set()
    assert amount_candidates("1,250", "arabic_marks") == set()


def test_arabic_marks_contradict_a_declared_ascii_format():
    assert amount_candidates("٣٥٠٫٠٠", "dot_decimal") == set()
    assert amount_candidates("٣٥٠٫٠٠", "comma_decimal") == set()


def test_rates_follow_the_declared_number_format():
    assert rate_candidates("14,5%", "comma_decimal") == {Decimal("14.5")}
    assert rate_candidates("14,5%", "dot_decimal") == set()

from decimal import Decimal

import pytest

from auditmate.field_canon import (
    CRITICAL_FIELDS,
    canonical_match,
    kind_of,
    length_class,
    parse_amount,
    parse_date,
    surface_match,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("١٨٬٠٢٢٫٨٣", "18022.83"),
        ("18,022.83", "18022.83"),
        ("559.00", "559.00"),
        ("21,571.50", "21571.50"),
        ("٢٠٠٣٢٫٦٥", "20032.65"),
        ("1.505,00", "1505.00"),
        ("1,250", "1250.00"),  # no two-digit tail: separator read as thousands
        (" ٢ ٣٩٢٫٥٠ ", "2392.50"),
    ],
)
def test_parse_amount_formats(text, expected):
    assert parse_amount(text) == Decimal(expected)


def test_parse_amount_rejects_text_without_digits():
    assert parse_amount("EGP") is None
    assert parse_amount("٫,") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("١ يونيو ٢٠٢٦", "2026-06-01"),
        ("يونيو ١ ٢٠٢٦", "2026-06-01"),  # token order does not matter
        ("٢٠٢٦ يونيو ١", "2026-06-01"),
        ("١٨/٠٥/٢٠٢٦", "2026-05-18"),
        ("25.09.2026", "2026-09-25"),
        ("٢٠٢٦-٠٥-١١", "2026-05-11"),
        ("1 June 2026", "2026-06-01"),
        ("16 أبريل 2026", "2026-04-16"),
        ("١٦ ابريل ٢٠٢٦", "2026-04-16"),
        ("٣ أغسطس ٢٠٢٦", "2026-08-03"),
    ],
)
def test_parse_date_formats(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text", ["", "٣١/٠٢/٢٠٢٦", "يونيو ٢٠٢٦", "13.13.2026", "١ ٢٠٢٦"])
def test_parse_date_rejects_invalid_or_incomplete(text):
    assert parse_date(text) is None


def test_kind_length_and_critical_presets():
    assert kind_of("total") == "amount" and kind_of("vendor_name") == "name"
    assert kind_of("something_new") == "text"
    assert length_class("SI-٢٠٢٦-٠٠٠١١") == "short"
    assert length_class("مؤسسة النسر لمواد النظافة") == "long"
    assert "vendor_address" not in CRITICAL_FIELDS and "total" in CRITICAL_FIELDS


def test_surface_match_is_whitespace_only():
    assert surface_match(" SI-٢٠٢٦-٠٠٠١١ ", "SI-٢٠٢٦-٠٠٠١١")
    assert not surface_match("SI-2026-00011", "SI-٢٠٢٦-٠٠٠١١")


def test_canonical_match_per_kind():
    # identifier printed in Arabic-Indic digits, read back in ASCII digits
    assert canonical_match("invoice_number", "SI-2026-00011", "SI-2026-00011", "SI-٢٠٢٦-٠٠٠١١")[0]
    assert canonical_match("invoice_number", "SI-٢٠٢٦-٠٠٠١١", "SI-2026-00011", "SI-٢٠٢٦-٠٠٠١١")[0]
    assert not canonical_match("po_number", "PO- 2026-00011", "PO-2026-00011", "x")[0]
    # amounts across scripts and separators
    assert canonical_match("total", "18,022.83", "18022.83", "١٨٬٠٢٢٫٨٣") == (
        True,
        True,
    )
    assert not canonical_match("total", "18,022.88", "18022.83", "x")[0]
    # dates
    assert canonical_match("invoice_date", "2026-06-01", "2026-06-01", "x")[0]
    assert canonical_match("invoice_date", "٢٠٢٦ يونيو ١", "2026-06-01", "x")[0]
    # currency accepts the code or the printed surface
    assert canonical_match("currency", "egp", "EGP", "EGP")[0] is False
    assert canonical_match("currency", "جنيه", "EGP", "جنيه")[0]


def test_canonical_match_reordered_only_for_text_fields():
    strict, reordered = canonical_match(
        "vendor_name", "النظافة لمواد النسر مؤسسة", "مؤسسة النسر لمواد النظافة", "x"
    )
    assert (strict, reordered) == (False, True)
    assert canonical_match(
        "vendor_name", "مؤسسة النسر لمواد النظافة", "مؤسسة النسر لمواد النظافة", ""
    )[0]
    assert canonical_match("vendor_name", "", "abc", "abc") == (False, False)
    assert canonical_match("invoice_number", "11-2026-SI", "SI-2026-00011", "x") == (
        False,
        False,
    )

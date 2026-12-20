import pytest

from auditmate.field_postprocess import RULES, postprocess_field


def test_amount_separator_keeps_digits_and_flags_nothing_when_clean():
    res = postprocess_field("total", "١٨٠٦٤٧،١٤")
    assert res.rules == ("amount_separator",) and res.status == "corrected"
    assert res.corrected == "180647.14" and res.raw == "١٨٠٦٤٧،١٤"
    untouched = postprocess_field("total", "18,022.83")
    assert untouched.status == "unchanged" and untouched.corrected == "18,022.83"


def test_amount_group_reversal_only_when_raw_shape_is_implausible():
    fixed = postprocess_field("total", "٧٩»١٢٨٧٣٩٣")
    assert fixed.rules == ("amount_group_reversal",) and fixed.corrected == "1287393.79"
    ambiguous = postprocess_field("total", "١٤»٦٤٧ ١٨٠")  # both orders look like amounts
    assert ambiguous.status == "needs_review" and ambiguous.corrected == ambiguous.raw
    assert ambiguous.review_reason == "ambiguous digit-group order"
    western = postprocess_field("total", "79.1287393")  # reversal needs Arabic-Indic digits
    assert "amount_group_reversal" not in western.rules


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("١٣٢٨١", "no decimal separator"),  # an inserted decimal would be a guess
        ("1O0.00", "letters inside an amount"),
        ("abc", "no digits"),
        ("", "empty output"),
    ],
)
def test_uncertain_amounts_are_left_untouched_and_flagged(raw, reason):
    res = postprocess_field("total", raw)
    assert res.status == "needs_review" and res.review_reason == reason
    assert res.corrected == raw and res.rules == ()


@pytest.mark.parametrize(
    "raw", ["١٨٠٦٤٧،١٤", "٧٩»١٢٨٧٣٩٣", "٣١٣٤٥٢،٩١", "١٤»٦٤٧ ١٨٠", "5 ,00", "12.5", "٢٠٣٢٫٦٥"]
)
def test_amount_rules_never_change_the_digits(raw):
    res = postprocess_field("subtotal", raw)  # the module asserts the invariant itself
    from auditmate.field_postprocess import _digit_multiset

    assert _digit_multiset(res.raw) == _digit_multiset(res.corrected)


def test_id_lookalike_repair_is_class_based():
    assert postprocess_field("po_number", "0RD-2026-00059").corrected == "ORD-2026-00059"
    assert postprocess_field("po_number", "P0-2026-00038").corrected == "PO-2026-00038"
    assert postprocess_field("po_number", "PO-2O26-O0038").corrected == "PO-2026-00038"
    mixed = postprocess_field("po_number", "A1B2-2026-00001")  # mixed run: left alone
    assert mixed.corrected == "A1B2-2026-00001" and mixed.status == "unchanged"
    single = postprocess_field("invoice_number", "SI-2026-0")  # 1-char run: left alone
    assert single.corrected == "SI-2026-0"


def test_id_spacing_and_review_flags():
    assert postprocess_field("po_number", "PO - 2026-00038,").corrected == "PO-2026-00038"
    spaced = postprocess_field("invoice_number", "SI 2026-00011")
    assert (
        spaced.status == "needs_review" and spaced.review_reason == "whitespace inside identifier"
    )
    assert postprocess_field("invoice_number", "ABC").review_reason == "identifier has no digits"


def test_date_is_only_flagged_never_rewritten():
    ok = postprocess_field("invoice_date", "١ يونيو ٢٠٢٦")
    assert ok.status == "unchanged" and ok.corrected == ok.raw
    bad = postprocess_field("invoice_date", "2026 82-200")
    assert bad.status == "needs_review" and bad.corrected == bad.raw


def test_currency_lexicon_maps_known_forms_and_never_collides_symbols():
    assert postprocess_field("currency", "جم").corrected == "EGP"
    assert postprocess_field("currency", "E£").corrected == "EGP"
    assert postprocess_field("currency", "€").corrected == "EUR"
    assert postprocess_field("currency", "SAR").status == "unchanged"
    dollar = postprocess_field("currency", "$")  # '$' once collided with '€'
    assert dollar.status == "needs_review" and dollar.corrected == "$"
    assert postprocess_field("currency", "دولار").review_reason == "ambiguous currency name"
    assert postprocess_field("currency", "E٤").review_reason == "unknown currency"


def test_other_fields_pass_through_and_enabled_limits_rules():
    assert postprocess_field("vendor_name", "Al Nesr Est").status == "unchanged"
    assert postprocess_field("vendor_name", "  ").status == "needs_review"
    only_spacing = postprocess_field("po_number", "P0 - 2026-00038", {"id_spacing"})
    assert only_spacing.rules == ("id_spacing",) and only_spacing.corrected == "P0-2026-00038"
    assert postprocess_field("total", "١٨٠٦٤٧،١٤", set()).corrected == "١٨٠٦٤٧،١٤"
    with pytest.raises(ValueError, match="unknown rule"):
        postprocess_field("total", "1", {"nope"})
    assert set(RULES) >= {"amount_separator", "id_lookalike", "currency_lexicon"}

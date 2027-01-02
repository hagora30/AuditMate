from datetime import date

import pytest

from auditmate.gate_b_bidi import (
    DecoderCapture,
    comparison_output,
    logical_text,
    numeric_decoder_output,
    text_equal,
)
from auditmate.text_norm import date_candidates


@pytest.mark.parametrize("arabic", [False, True])
@pytest.mark.parametrize("separator", ["-", "/", "."])
@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (("14", "05", "2026"), {date(2026, 5, 14)}),
        (("06", "12", "2026"), {date(2026, 6, 12), date(2026, 12, 6)}),
        (("2026", "03", "28"), {date(2026, 3, 28)}),
    ],
)
def test_numeric_decoder_preserves_order(arabic, separator, parts, expected):
    raw = separator.join(parts)
    if arabic:
        raw = raw.translate(str.maketrans("0123456789", "".join(chr(0x660 + i) for i in range(10))))
    assert numeric_decoder_output(raw) == raw
    assert date_candidates(numeric_decoder_output(raw)) == expected


def test_display_order_is_never_used_for_numeric_decoder():
    from bidi.algorithm import get_display

    raw = "\u0660\u0666-\u0661\u0662-\u0662\u0660\u0662\u0666"
    assert get_display(raw) != raw
    assert len(date_candidates(numeric_decoder_output(raw))) == 2


@pytest.mark.parametrize(
    ("prediction", "reference", "equal"),
    [
        ("مركز الأندلس الطبي", "مركز الأندلس الطبي", True),
        ("الطبي الأندلس مركز", "مركز الأندلس الطبي", False),
        ("  EGP ", "EGP", True),
        ("شركة ABC ١٢", "شركة ABC 12", True),
        ("ABC شركة 12", "شركة ABC 12", False),
        ("\u200fج.م", "ج.م", True),
        ("ج.م", "جنيه مصري", False),
    ],
)
def test_logical_comparison_preserves_order(prediction, reference, equal):
    assert text_equal(prediction, reference) is equal
    assert logical_text(prediction) == logical_text(logical_text(prediction))


def test_decoder_capture_preserves_result():
    result = (["شركة ABC"], [0.9])
    capture = DecoderCapture(lambda _: result)
    assert capture(None) is result
    assert capture.last == ["شركة ABC"]


def test_checkpoint_output_contract_does_not_use_reference():
    assert comparison_output(model="full", decoder="شركة ABC", public="ABC شركة") == "شركة ABC"
    assert (
        comparison_output(model="pretrained", decoder="ABC شركة", public="شركة ABC") == "شركة ABC"
    )
    with pytest.raises(ValueError, match="unknown checkpoint"):
        comparison_output(model="unknown", decoder="", public="")

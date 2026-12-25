import pytest

from auditmate.gate_b_bidi import DecoderCapture, comparison_output, logical_text, text_equal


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

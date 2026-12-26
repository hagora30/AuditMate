from PIL import Image

from auditmate.gate_b_candidate import candidate_route, output_text, quality_features, review_curve


def test_candidate_routes_and_output_contract():
    for kind in ("amount", "date", "currency", "name"):
        assert candidate_route(kind) == "full"
    assert candidate_route("id") == "pretrained"
    assert candidate_route("unknown") == "pretrained"
    assert output_text("name", "full", "شركة ABC", "ABC شركة") == "شركة ABC"
    assert output_text("name", "pretrained", "ABC شركة", "شركة ABC") == "شركة ABC"
    assert output_text("amount", "full", "321", "123") == "123"


def test_quality_and_review_denominators():
    features = quality_features(Image.new("L", (20, 20), 255))
    assert features == {"contrast": 0, "detail": 0}
    curve = review_curve(
        [{"detail": 0, "wrong": 1}, {"detail": 4, "wrong": 1}, {"detail": 5, "wrong": 0}]
    )
    at_three = next(r for r in curve if r["detail_below"] == 3)
    assert at_three["flagged"] == 1
    assert at_three["caught"] == 1
    assert at_three["silent_wrong"] == 1
    assert at_three["accepted_error_rate"] == 0.5

import pytest

from auditmate.gate_b_routing import read_predictions, route


@pytest.mark.parametrize("kind", ["amount", "date"])
def test_tuned_kinds(kind):
    assert route(kind) == "full"


@pytest.mark.parametrize("kind", ["id", "currency", "name", "unknown"])
def test_pretrained_fallback(kind):
    assert route(kind) == "pretrained"


def test_duplicate_predictions_rejected(tmp_path):
    path = tmp_path / "pred.csv"
    path.write_text("key,prediction\na,one\na,two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path)

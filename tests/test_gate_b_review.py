from auditmate.gate_b_review import (
    amount_value,
    calibrate,
    consistency,
    measure,
    partition,
    reasons,
)


def row(key, field="total", prediction="10.00", confidence=0.95, wrong=0):
    return {
        "key": key,
        "field": field,
        "kind": "amount",
        "prediction": prediction,
        "confidence": confidence,
        "detail": 5,
        "wrong": wrong,
    }


def test_partition_and_amount_validation():
    assert partition("txn1") == partition("txn1")
    assert amount_value("١٬٢٣٤٫٥٠") is not None
    assert amount_value("12x34") is None
    assert amount_value("123.456") is None


def test_consistency_uses_predictions_only():
    rows = [
        row("doc#subtotal", "subtotal", "10.00"),
        row("doc#tax_total", "tax_total", "2.00"),
        row("doc#total", "total", "13.00"),
    ]
    checks = consistency(rows)
    assert all(v == ["amount_sum_mismatch"] for v in checks.values())
    rows[-1]["prediction"] = "12.00"
    assert not any(consistency(rows).values())
    assert not any(consistency(rows[:2]).values())


def test_false_accept_and_rejection_denominators():
    rows = [row("a", confidence=0.4), row("b", wrong=1), row("c", confidence=0.3, wrong=1)]
    checks = consistency(rows)
    m = measure(rows, 0.8, 0, checks)
    assert m["false_accepts"] == 1 and m["false_rejections"] == 1
    assert m["silent_error_rate"] == 1 and m["false_rejection_rate"] == 1
    assert "low_or_invalid_confidence" in reasons(row("x", confidence=float("nan")), 0, 0, [])


def test_infeasible_calibration_is_not_a_pass():
    rows = [row("a", wrong=1), row("b", wrong=1)]
    result = calibrate(rows, consistency(rows))
    assert not result["empirical_feasible"]

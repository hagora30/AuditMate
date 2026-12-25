from auditmate.gate_b_signals import date_value, flags, name_value, signals


def row(key, field, kind, prediction):
    return {
        "key": key,
        "field": field,
        "kind": kind,
        "prediction": prediction,
        "transaction_id": "t",
        "confidence": 0.99,
        "detail": 5,
    }


def test_dates_require_complete_valid_surfaces():
    assert date_value("٢٠٢٦-٠٤-٢٩") == "2026-04-29"
    assert date_value("29/02/2025") is None
    assert date_value("junk 2026-04-29") is None
    assert date_value("2026") is None


def test_names_use_distinct_documents_and_never_correct_spelling():
    rows = [
        row("a#buyer_name", "buyer_name", "name", "شركة النور"),
        row("b#buyer_name", "buyer_name", "name", "شركة النور"),
        row("c#buyer_name", "buyer_name", "name", "شركة النرر"),
        row("d#vendor_name", "vendor_name", "name", "شركة أخرى"),
    ]
    evidence = signals(rows)
    assert evidence[rows[0]["key"]]["name_support"]
    assert evidence[rows[2]["key"]]["name_near_only"]
    assert not evidence[rows[3]["key"]]["name_support"]
    assert name_value("ABC شركة") != name_value("شركة ABC")


def test_order_check_and_threshold_flags():
    rows = [
        row("a#invoice_date", "invoice_date", "date", "2026-05-01"),
        row("a#due_date", "due_date", "date", "2026-04-01"),
    ]
    evidence = signals(rows)
    params = {"name_policy": "none", "date_confidence": 0.95, "date_evidence": True}
    assert evidence[rows[0]["key"]]["date_order"]
    assert "date_order" in flags(rows[0], evidence[rows[0]["key"]], [], params)

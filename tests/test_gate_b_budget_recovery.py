from auditmate.gate_b_budget_recovery import date_evidence, numeric_parts


def row(key, prediction, confidence=0.99):
    return {"key": key, "kind": "date", "prediction": prediction, "confidence": confidence}


def test_same_document_peer_suggests_order_without_using_labels():
    rows = [
        row("a#invoice_date", "03/04/2026"),
        row("a#due_date", "22/04/2026"),
        row("b#due_date", "04/22/2026"),
    ]
    evidence = date_evidence(rows)
    assert evidence["a#invoice_date"]["status"] == "document_order"
    assert evidence["a#invoice_date"]["resolved"] == "2026-04-03"
    assert evidence["a#invoice_date"]["evidence_keys"] == ["a#due_date"]
    assert numeric_parts("03/04-2026") is None


def test_missing_or_low_confidence_peer_keeps_ambiguity():
    rows = [row("a#invoice_date", "03/04/2026"), row("a#due_date", "22/04/2026", 0.7)]
    assert date_evidence(rows)["a#invoice_date"]["status"] == "ambiguous"

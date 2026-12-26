from auditmate.gate_b_hybrid_review import error_pattern, evidence_for, flag, id_valid


def test_id_format_rejects_lookalikes_and_missing_digits():
    assert id_valid("po_number", "PO-2026-00194")
    assert not id_valid("po_number", "P0-2026-00194")
    assert not id_valid("po_number", "PO-2026-0194")
    assert id_valid("delivery_number", "GRN-2026-00340-1")
    assert not id_valid("delivery_number", "GRN-2026-00340")


def test_po_conflict_only_across_documents():
    rows = [
        {
            "key": "a#po_number",
            "field": "po_number",
            "kind": "id",
            "transaction_id": "t",
            "prediction": "PO-2026-00194",
        },
        {
            "key": "b#po_number",
            "field": "po_number",
            "kind": "id",
            "transaction_id": "t",
            "prediction": "PO-2026-00195",
        },
    ]
    evidence = evidence_for(rows)
    assert all(evidence[r["key"]]["id_conflict"] for r in rows)
    assert "id_peer_conflict" in flag(
        {**rows[0], "confidence": 0.99},
        evidence[rows[0]["key"]],
        [],
        {"id": (0.9, "checks")},
    )


def test_missing_name_support_requires_review_and_empty_is_never_accepted():
    row = {"kind": "name", "prediction": "", "confidence": 0.99}
    assert set(flag(row, {"name_support": False}, [], {"name": (0, "support")})) == {
        "empty",
        "name_no_peer_support",
    }


def test_date_error_categories_preserve_order():
    assert error_pattern("2026-08-12", "12-08-2026", "date")["category"] == "surface_only"
    assert error_pattern("2026-08-12", "2026-12-08", "date")["category"] == "day_month_swap"

from auditmate.gate_b_hybrid_review import error_pattern, id_valid


def test_id_validation_does_not_repair_lookalikes_or_padding():
    assert id_valid("po_number", "PO-2026-00194")
    assert not id_valid("po_number", "P0-2026-00194")
    assert not id_valid("po_number", "PO-202600194")
    assert not id_valid("po_number", "PO-2026-0194")


def test_arabic_name_edits_distinguish_deletion_and_substitution():
    deletion = error_pattern("المحبة", "الحبة", "name")["edits"]
    substitution = error_pattern("الإبداع", "الإيداع", "name")["edits"]
    assert deletion[0]["op"] == "delete"
    assert substitution[0]["op"] == "replace"

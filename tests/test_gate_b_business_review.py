from auditmate.gate_b_business_review import business_equal, currency_value, unambiguous_date


def test_currency_requires_complete_unambiguous_alias():
    assert currency_value("E£") == "EGP"
    assert currency_value("ج.م") == "EGP"
    assert currency_value("EGP") == "EGP"
    assert currency_value("£") is None
    assert currency_value("$") is None
    assert not business_equal({"kind": "currency", "label": "E£", "prediction": "£"})


def test_date_business_correctness_is_separate_from_surface():
    assert business_equal({"kind": "date", "label": "2026-08-22", "prediction": "22-08-2026"})
    assert not business_equal({"kind": "date", "label": "2026-08-12", "prediction": "08-12-2026"})
    assert not business_equal({"kind": "date", "label": "2026-02-28", "prediction": "31-02-2026"})
    assert unambiguous_date("03/04/2026") is None
    assert unambiguous_date("2026-04-03").isoformat() == "2026-04-03"

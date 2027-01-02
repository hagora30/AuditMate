from datetime import date

from auditmate.gate_b_synthetic_v3 import calendar_correct, surface_correct


def test_calendar_and_transcription_are_separate():
    assert calendar_correct("2026-05-14", date(2026, 5, 14))
    assert not surface_correct("2026-05-14", "14-05-2026")
    assert not calendar_correct("2026-05-14", None)
    assert surface_correct("14-05-2026", "14-05-2026")

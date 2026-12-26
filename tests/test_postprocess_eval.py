import csv

import pytest

from auditmate import postprocess_eval as pe

COLUMNS = ["key", "engine", "doc_id", "field", "surface", "value", "hypothesis", "canonical_exact"]


def _row(i, field, surface, value, hypothesis, engine="e1", ok="0"):
    return {
        "key": f"d{i}#{field}",
        "engine": engine,
        "doc_id": f"d{i}",
        "field": field,
        "surface": surface,
        "value": value,
        "hypothesis": hypothesis,
        "canonical_exact": ok,
    }


def _rows():
    return [
        _row(1, "total", "١٨٬٠٢٢٫٨٣", "18022.83", "١٨٠٢٢،٨٣"),  # separator fix -> right
        _row(2, "total", "١٣٢٫٨١", "132.81", "13281"),  # no decimal: flagged, wrong
        _row(3, "total", "559.00", "559.00", "559.00", ok="1"),  # already right
        _row(4, "po_number", "PO-2026-00038", "PO-2026-00038", "P0-2026-00038"),  # lookalike
        _row(5, "po_number", "PO-2026-00039", "PO-2026-00039", "PO-2026-00039", ok="1"),
        _row(6, "invoice_date", "x", "2026-06-01", "garbage"),  # flagged, wrong
    ]


def test_process_rows_keeps_raw_and_adds_columns():
    out = pe.process_rows(_rows())
    first = out[0]
    assert first["hypothesis"] == "١٨٠٢٢،٨٣" and first["pp_hypothesis"] == "18022.83"
    assert first["pp_rules"] == "amount_separator" and first["pp_status"] == "corrected"
    assert first["canonical_exact_pp"] == 1 and first["canonical_exact"] == "0"
    assert out[1]["pp_status"] == "needs_review" and out[1]["canonical_exact_pp"] == 0
    assert out[3]["pp_hypothesis"] == "PO-2026-00038" and out[3]["canonical_exact_pp"] == 1


def test_rule_report_counts_fixes_harms_and_neutral():
    report = {(r["engine"], r["rule"]): r for r in pe.rule_report(_rows())}
    sep = report[("e1", "amount_separator")]
    assert (sep["applied"], sep["fixes"], sep["harms"]) == (1, 1, 0)
    assert sep["precision"] == 1.0 and sep["precision_effective"] == 1.0
    assert sep["scope_items"] == 3 and sep["scope_failures"] == 2
    assert sep["recall"] == pytest.approx(0.5)
    assert sep["net_points"] == pytest.approx(100 / 3)
    look = report[("e1", "id_lookalike")]
    assert (look["applied"], look["fixes"], look["scope_items"]) == (1, 1, 2)
    assert ("e1", "currency_lexicon") not in report  # no currency rows: rule not in scope


def test_rule_report_records_a_harmful_application():
    # the raw text was right under the strict match, the 'repair' makes it wrong
    rows = [_row(1, "po_number", "P0-1", "P0-1", "P0-1", ok="1")]
    rule = {r["rule"]: r for r in pe.rule_report(rows)}["id_lookalike"]
    assert (rule["applied"], rule["fixes"], rule["harms"]) == (1, 0, 1)
    assert rule["precision"] == 0.0 and rule["net_points"] == -100.0


def test_kind_report_review_fallback_statistics():
    kinds = {(r["engine"], r["kind"]): r for r in pe.kind_report(pe.process_rows(_rows()))}
    amount = kinds[("e1", "amount")]
    assert amount["items"] == 3 and amount["raw_exact"] == pytest.approx(1 / 3)
    assert amount["pp_exact"] == pytest.approx(2 / 3)
    assert amount["flagged_for_review"] == 1 and amount["wrong_flagged"] == 1
    assert amount["wrong_unflagged"] == 0 and amount["review_recall"] == 1.0
    assert amount["auto_accept_coverage"] == pytest.approx(2 / 3)
    assert amount["auto_accept_accuracy"] == 1.0
    assert kinds[("e1", "all")]["items"] == 6


def test_evaluate_writes_files_and_cli(tmp_path, capsys):
    src = tmp_path / "fields.csv"
    with src.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(_rows())
    assert pe.main([str(src), "--out", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "amount_separator" in text and "per field kind" in text
    rows = list(csv.DictReader((tmp_path / "out" / "fields_pp.csv").open(encoding="utf-8-sig")))
    assert set(pe.PP_COLUMNS) <= set(rows[0]) and rows[0]["hypothesis"] == "١٨٠٢٢،٨٣"
    assert (tmp_path / "out" / "pp_report.json").exists()
    with pytest.raises(ValueError, match="no field rows"):
        empty = tmp_path / "empty.csv"
        empty.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
        pe.evaluate([empty], tmp_path / "o2")

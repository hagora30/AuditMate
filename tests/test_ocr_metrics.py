import pytest

from auditmate.ocr_metrics import (
    ScoreBucket,
    classify_script,
    edit_distance,
    fold_text,
    normalize_whitespace,
    score_pairs,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("فاتورة ضريبية", "arabic"),
        ("Total Due", "latin"),
        ("فاتورة Total", "mixed_ar_en"),
        ("1,250.00", "numeric"),
        ("١٢٣", "numeric"),
        ("---", "other"),
        ("فاتورة 123", "arabic"),
    ],
)
def test_classify_script(text, expected):
    assert classify_script(text) == expected


def test_edit_distance_basic():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance(["a", "b"], ["a", "c"]) == 1


def test_normalize_strips_bidi_marks_and_collapses_space():
    assert normalize_whitespace("  4521 \u200fرقم\u200e   x ") == "4521 رقم x"


def test_fold_text_arabic_variants_and_digits():
    assert fold_text("إجمالي") == fold_text("اجمالي")
    assert fold_text("مُحَمَّد") == "محمد"
    assert fold_text("ـــب") == "ب"
    assert fold_text("على") == fold_text("علي")
    assert fold_text("١٢٣ ۴۵") == "123 45"
    # ta marbuta and ha stay distinct
    assert fold_text("فاتورة") != fold_text("فاتوره")


def test_strict_and_folded_differ_only_by_orthography():
    report = score_pairs([("إجمالي", "اجمالي")])
    strict = {r["script"]: r for r in report.as_rows() if r["view"] == "strict"}
    folded = {r["script"]: r for r in report.as_rows() if r["view"] == "folded"}
    assert strict["arabic"]["cer"] == pytest.approx(1 / 6)
    assert folded["arabic"]["cer"] == 0.0


def test_cer_wer_micro_average_and_exact_match():
    report = score_pairs([("abcd", "abcd"), ("ab cd", "ab xd")])
    row = next(r for r in report.as_rows() if r["view"] == "strict" and r["script"] == "latin")
    assert row["lines"] == 2
    assert row["cer"] == pytest.approx(1 / 9)  # 1 edit over 4 + 5 chars
    assert row["wer"] == pytest.approx(1 / 3)  # 1 wrong word over 1 + 2 words
    assert row["exact_match"] == 0.5


def test_empty_hypothesis_is_all_deletions():
    b = ScoreBucket()
    b.add("ab cd", "")
    assert b.cer == 1.0
    assert b.wer == 1.0


def test_empty_reference_is_skipped_not_scored():
    report = score_pairs([("   ", "garbage"), ("abc", "abc")])
    rows = {r["script"]: r for r in report.as_rows() if r["view"] == "strict"}
    assert rows["all"]["lines"] == 1
    assert rows["all"]["skipped_empty_ref"] == 1
    assert rows["all"]["cer"] == 0.0


def test_script_class_comes_from_reference_not_hypothesis():
    report = score_pairs([("abc", "فاتورة")])
    scripts = {r["script"] for r in report.as_rows() if r["view"] == "strict"}
    assert scripts == {"latin", "all"}


def test_ordered_view_accepts_reversed_reference_token_order():
    # CORU stores tokens in left-to-right box order; engines emit Arabic logically.
    report = score_pairs([("عدد الاصناف 7", "7 الاصناف عدد")])
    rows = {(r["view"], r["script"]): r for r in report.as_rows()}
    assert rows[("strict", "all")]["cer"] > 0.0
    assert rows[("ordered", "all")]["cer"] == 0.0
    assert rows[("ordered", "all")]["wer"] == 0.0


def test_ordered_view_never_scores_worse_than_folded():
    report = score_pairs([("a b c", "a b d"), ("x y", "q")])
    rows = {(r["view"], r["script"]): r for r in report.as_rows()}
    assert rows[("ordered", "all")]["cer"] <= rows[("folded", "all")]["cer"]


def test_fold_text_maps_arabic_separators_and_digits_for_amounts():
    assert fold_text("١٨٬٠٢٢٫٨٣") == "18,022.83"
    assert fold_text("١٨٬٠٢٢٫٨٣") == fold_text("18,022.83")
    # strict view leaves separators untouched so character accuracy stays visible
    assert normalize_whitespace("١٨٬٠٢٢٫٨٣") == "١٨٬٠٢٢٫٨٣"


def test_score_bucket_accepts_alternative_reference_order():
    b = ScoreBucket()
    b.add("a b c", "c b a", best_order=True)
    assert b.char_edits == 0
    b = ScoreBucket()
    b.add("x y z", "y x z", alt_refs=("y x z",))  # e.g. visual left-to-right order
    assert b.char_edits == 0 and b.exact == 1
    b = ScoreBucket()
    b.add("x y z", "y x z")
    assert b.char_edits > 0

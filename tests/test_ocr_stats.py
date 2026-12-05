import csv

import pytest

from auditmate.ocr_metrics import score_pairs
from auditmate.ocr_stats import (
    LineScore,
    bootstrap_ci,
    bootstrap_mean,
    common_images,
    format_summary,
    load_runs,
    main,
    paired_bootstrap_diff,
    paired_bootstrap_mean_diff,
    score_line,
    summarise,
)


def _ls(edits, total=10, word_edits=1, word_total=2, exact=0, script="latin"):
    return LineScore(script, edits, total, word_edits, word_total, exact)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "script", "engine", "reference", "hypothesis", "error"])
        for image, engine, ref, hyp in rows:
            w.writerow([image, "latin", engine, ref, hyp, ""])


def test_score_line_matches_script_report_for_every_view():
    pairs = [("إجمالي المبلغ", "المبلغ اجمالي"), ("Total 10", "Total 1O"), ("a b", "a")]
    report = score_pairs(pairs)
    rows = {(r["view"], r["script"]): r for r in report.as_rows()}
    for view in ("strict", "folded", "ordered"):
        scores = [score_line(r, h, view) for r, h in pairs]
        edits = sum(s.char_edits for s in scores)
        total = sum(s.char_total for s in scores)
        assert edits / total == pytest.approx(rows[(view, "all")]["cer"])


def test_score_line_rejects_unknown_view_and_skips_empty_reference():
    with pytest.raises(ValueError, match="view"):
        score_line("a", "a", "bogus")
    assert score_line("   ", "garbage") is None


def test_bootstrap_ci_point_equals_micro_average():
    scores = [_ls(2, 10), _ls(0, 10), _ls(5, 20)]
    point, lo, hi = bootstrap_ci(scores, "cer", n_boot=300, seed=1)
    assert point == pytest.approx(7 / 40)
    assert lo <= point <= hi


def test_bootstrap_ci_collapses_when_all_lines_identical():
    point, lo, hi = bootstrap_ci([_ls(3, 10)] * 25, "cer", n_boot=200, seed=0)
    assert point == lo == hi == pytest.approx(0.3)


def test_bootstrap_ci_is_reproducible_and_seed_sensitive():
    scores = [_ls(i % 5, 10) for i in range(40)]
    assert bootstrap_ci(scores, n_boot=200, seed=3) == bootstrap_ci(scores, n_boot=200, seed=3)
    assert bootstrap_ci(scores, n_boot=200, seed=3) != bootstrap_ci(scores, n_boot=200, seed=4)


def test_bootstrap_ci_exact_and_wer_metrics():
    scores = [_ls(0, exact=1), _ls(1, exact=0), _ls(0, exact=1), _ls(2, exact=0)]
    point, _, _ = bootstrap_ci(scores, "exact", n_boot=100)
    assert point == pytest.approx(0.5)
    point, _, _ = bootstrap_ci(scores, "wer", n_boot=100)
    assert point == pytest.approx(4 / 8)
    with pytest.raises(ValueError, match="metric"):
        bootstrap_ci(scores, "nope")
    with pytest.raises(ValueError, match="no scored lines"):
        bootstrap_ci([])


def test_paired_diff_sign_and_interval_exclude_zero_when_always_better():
    better = [_ls(1, 10) for _ in range(60)]
    worse = [_ls(4, 10) for _ in range(60)]
    diff, lo, hi = paired_bootstrap_diff(better, worse, "cer", n_boot=200)
    assert diff == pytest.approx(-0.3)
    assert hi < 0  # interval excludes zero


def test_paired_diff_includes_zero_for_equal_engines_and_checks_lengths():
    same = [_ls(i % 3, 10) for i in range(50)]
    diff, lo, hi = paired_bootstrap_diff(same, list(same), "cer", n_boot=100)
    assert diff == lo == hi == 0.0
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap_diff(same, same[:-1])


def test_load_runs_and_common_images_across_files(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_csv(a, [("1.jpg", "e1", "x", "x"), ("2.jpg", "e1", "y", "z")])
    _write_csv(b, [("2.jpg", "e2", "y", "y"), ("3.jpg", "e2", "w", "w")])
    runs = load_runs([a, b])
    assert set(runs) == {"e1", "e2"}
    assert common_images(runs) == ["2.jpg"]


def test_load_runs_rejects_same_engine_in_two_files(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _write_csv(a, [("1.jpg", "e1", "x", "x")])
    _write_csv(b, [("2.jpg", "e1", "y", "y")])
    with pytest.raises(ValueError, match="appears in both"):
        load_runs([a, b])


def test_summarise_with_baseline_and_formatting(tmp_path):
    rows = []
    for i in range(40):
        ref = f"word{i:02d}"
        rows.append((f"{i}.jpg", "good", ref, ref))
        rows.append((f"{i}.jpg", "bad", ref, ref[:-2] + "xx"))
    path = tmp_path / "lines.csv"
    _write_csv(path, rows)
    result = summarise([path], view="strict", n_boot=150, baseline="good", min_lines=10)
    cer = {(r["engine"], r["script"]): r["cer"]["point"] for r in result["intervals"]}
    assert cer[("good", "all")] == 0.0 and cer[("bad", "all")] == pytest.approx(2 / 6)
    diff = next(r for r in result["differences"] if r["script"] == "all")
    assert diff["cer"]["excludes_zero"] and diff["cer"]["diff"] > 0
    text = format_summary(result)
    assert "good" in text and "bad" in text and "paired differences" in text
    with pytest.raises(ValueError, match="baseline"):
        summarise([path], baseline="missing", n_boot=50)


def test_cli_writes_json(tmp_path, capsys):
    path = tmp_path / "lines.csv"
    _write_csv(path, [(f"{i}.jpg", "e1", "abc", "abd") for i in range(35)])
    out = tmp_path / "ci.json"
    assert main([str(path), "--view", "strict", "--n-boot", "50", "--json", str(out)]) == 0
    assert "e1" in capsys.readouterr().out
    assert out.exists() and '"intervals"' in out.read_text(encoding="utf-8")


def test_score_line_reference_ltr_only_helps_ordered_view():
    ref, ltr, hyp = "٢ Door lock ٣٩٢٫٥٠", "٣٩٢٫٥٠ Door lock ٢", "٣٩٢٫٥٠ Door lock ٢"
    base = score_line(ref, hyp, "ordered")
    with_ltr = score_line(ref, hyp, "ordered", reference_ltr=ltr)
    assert with_ltr.char_edits == 0 < base.char_edits
    strict = score_line(ref, hyp, "strict", reference_ltr=ltr)
    assert strict.char_edits == score_line(ref, hyp, "strict").char_edits


def test_cluster_bootstrap_is_wider_than_line_bootstrap_for_correlated_lines():
    # 20 documents of 10 lines each; every line in a document has the same CER
    scores, clusters = [], []
    for doc in range(20):
        edits = 0 if doc % 2 == 0 else 8
        for _ in range(10):
            scores.append(_ls(edits, 10))
            clusters.append(f"doc{doc}")
    p1, lo1, hi1 = bootstrap_ci(scores, "cer", n_boot=400, seed=1)
    p2, lo2, hi2 = bootstrap_ci(scores, "cer", n_boot=400, seed=1, clusters=clusters)
    assert p1 == p2 == pytest.approx(0.4)
    assert (hi2 - lo2) > 2 * (hi1 - lo1)


def test_cluster_bootstrap_validates_alignment():
    with pytest.raises(ValueError, match="align"):
        bootstrap_ci([_ls(1), _ls(2)], clusters=["a"])


def test_paired_cluster_diff_uses_same_documents_for_both_engines():
    a = [_ls(1, 10) for _ in range(40)]
    b = [_ls(3, 10) for _ in range(40)]
    clusters = [f"d{i // 4}" for i in range(40)]
    diff, lo, hi = paired_bootstrap_diff(a, b, "cer", n_boot=200, clusters=clusters)
    assert diff == pytest.approx(-0.2) and hi < 0


def test_bootstrap_mean_binary_with_clusters_and_pairing():
    vals = [1, 1, 0, 1, 0, 0, 1, 1]
    clusters = ["a", "a", "b", "b", "c", "c", "d", "d"]
    point, lo, hi = bootstrap_mean(vals, n_boot=200, clusters=clusters)
    assert point == pytest.approx(5 / 8) and lo <= point <= hi
    diff, lo, hi = paired_bootstrap_mean_diff(vals, [1] * 8, n_boot=200, clusters=clusters)
    assert diff == pytest.approx(-3 / 8) and hi <= 0
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap_mean_diff([1], [1, 0])
    with pytest.raises(ValueError, match="no values"):
        bootstrap_mean([])


def test_summarise_cluster_by_and_use_ltr(tmp_path):
    path = tmp_path / "lines.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "image",
                "script",
                "engine",
                "reference",
                "hypothesis",
                "error",
                "doc_id",
                "reference_ltr",
            ]
        )
        for i in range(40):
            doc = f"d{i // 5}"
            ref = f"alpha beta{i:02d}"
            for engine, hyp in (("e1", f"beta{i:02d} alpha"), ("e2", ref)):
                w.writerow(
                    [
                        f"{doc}#p0#l{i}",
                        "latin",
                        engine,
                        ref,
                        hyp,
                        "",
                        doc,
                        f"beta{i:02d} alpha",
                    ]
                )
    plain = summarise([path], view="ordered", n_boot=100, baseline="e2", min_lines=10)
    clustered = summarise(
        [path],
        n_boot=100,
        baseline="e2",
        min_lines=10,
        cluster_by="doc_id",
        use_ltr=True,
    )
    assert clustered["clusters"] == 8 and clustered["use_ltr"]
    assert "8 doc_id clusters" in format_summary(clustered)
    assert plain["clusters"] is None
    with pytest.raises(ValueError, match="no column"):
        summarise([path], n_boot=50, cluster_by="missing_col", min_lines=10)

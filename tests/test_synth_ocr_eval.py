import csv
import json

import pytest
from PIL import Image

from auditmate import synth_ocr_eval as se


def _word(i, text, bbox, line_id, order, page=0):
    return {
        "id": f"w{i:04d}",
        "page": page,
        "text": text,
        "bbox": bbox,
        "script": "ar",
        "block_id": "b01",
        "line_id": line_id,
        "reading_order": order,
        "role": "other",
    }


def _make_dataset(root):
    (root / "annotations").mkdir(parents=True)
    (root / "images").mkdir()
    docs = {
        "inv_d1": ("train", "severe"),
        "inv_d2": ("validation", "mild"),
        "po_d3": ("train", "clean"),
    }
    splits = {}
    for doc_id, (split, level) in docs.items():
        splits[doc_id] = {
            "split": split,
            "transaction_id": "txn",
            "template_id": "T1",
            "font_id": "Amiri",
            "name_pool_id": "p",
            "degradation_level": level,
        }
        Image.new("L", (400, 200), 255).save(root / "images" / f"{doc_id}_p0.png")
        words = [
            # Arabic line: logical order is right-to-left, so word 'b' is leftmost
            _word(0, "ab", [300, 20, 360, 50], "l01", 1),
            _word(1, "cd", [200, 20, 280, 50], "l01", 2),
            _word(2, "Total", [20, 100, 90, 130], "l02", 3),
            _word(3, "  ", [100, 100, 120, 130], "l02", 4),  # blank text is ignored
            _word(4, " ", [10, 150, 20, 160], "l03", 5),  # whole line blank: skipped
        ]
        ann = {
            "doc_id": doc_id,
            "doc_type": "invoice",
            "words": words,
            "pages": [
                {
                    "page": 0,
                    "width": 400,
                    "height": 200,
                    "image": f"images/{doc_id}_p0.png",
                }
            ],
        }
        (root / "annotations" / f"{doc_id}.json").write_text(json.dumps(ann))
    (root / "splits.json").write_text(json.dumps({"format_version": "0.2", "documents": splits}))
    return root


class _Fake:
    def __init__(self, name="fake", fail=False, text=None):
        self.name, self._fail, self._text = name, fail, text

    def recognize(self, image):
        if self._fail:
            raise RuntimeError("boom")
        return self._text if self._text is not None else "ab cd"


def test_line_reference_logical_and_ltr_orders():
    words = [
        _word(0, "ab", [300, 0, 360, 10], "l", 1),
        _word(1, "cd", [200, 0, 280, 10], "l", 2),
    ]
    assert se.line_reference(words, "logical") == "ab cd"
    assert se.line_reference(words, "ltr") == "cd ab"
    with pytest.raises(ValueError, match="order"):
        se.line_reference(words, "visual")


def test_line_box_unions_pads_and_clamps_to_page():
    words = [
        _word(0, "a", [5, 8, 20, 30], "l", 1),
        _word(1, "b", [30, 10, 90, 40], "l", 2),
    ]
    assert se.line_box(words, (100, 100), pad=6) == (0, 2, 96, 46)
    assert se.line_box(words, (50, 40), pad=6) == (0, 2, 50, 40)


def test_select_docs_filters_and_samples_deterministically(tmp_path):
    splits = se.load_splits(_make_dataset(tmp_path))
    assert se.select_docs(splits, "train") == ["inv_d1", "po_d3"]
    assert se.select_docs(splits, "train", levels=("clean",)) == ["po_d3"]
    one = se.select_docs(splits, "train", limit_docs=1, seed=4)
    assert one == se.select_docs(splits, "train", limit_docs=1, seed=4) and len(one) == 1


def test_iter_lines_crops_skip_blank_and_carry_metadata(tmp_path):
    root = _make_dataset(tmp_path)
    splits = se.load_splits(root)
    lines = list(se.iter_lines(root, ["inv_d1"], splits, pad=6))
    assert [(x.key, x.reference) for x in lines] == [
        ("inv_d1#p0#l01", "ab cd"),
        ("inv_d1#p0#l02", "Total"),
    ]
    first = lines[0]
    assert first.image.size == (172, 42)  # (360+6)-(200-6) wide, (50+6)-(20-6) tall
    assert (first.split, first.level, first.doc_type) == ("train", "severe", "invoice")
    ltr = list(se.iter_lines(root, ["inv_d1"], splits, order="ltr"))
    assert ltr[0].reference == "cd ab"


def test_iter_lines_missing_annotation_errors_unless_allowed(tmp_path):
    root = _make_dataset(tmp_path)
    splits = se.load_splits(root)
    splits["ghost"] = dict(splits["inv_d1"])
    with pytest.raises(FileNotFoundError):
        list(se.iter_lines(root, ["ghost"], splits))
    assert list(se.iter_lines(root, ["ghost"], splits, allow_missing=True)) == []


def test_run_eval_writes_outputs_and_reports_by_level(tmp_path):
    root = _make_dataset(tmp_path / "data")
    out = tmp_path / "out"
    reports = se.run_eval(root, [_Fake()], out, split="train", progress_every=0)
    assert set(reports) == {("fake", "severe"), ("fake", "clean")}
    rows = list(csv.DictReader((out / "lines.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 4 and set(rows[0]) == set(se.CSV_COLUMNS)
    assert {r["level"] for r in rows} == {"severe", "clean"}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["lines_read"] == 4 and summary["documents"] == 2
    assert summary["failed_lines"] == {"fake": 0}
    row = next(
        r
        for r in summary["results"]
        if r["level"] == "severe" and r["view"] == "strict" and r["script"] == "latin"
    )
    # the fake always answers "ab cd": exact for that line, 5 edits for "Total"
    assert row["lines"] == 2 and row["cer"] == pytest.approx(0.5)
    assert "severe" in se.format_by_level(reports)


def test_run_eval_max_lines_and_empty_selection(tmp_path):
    root = _make_dataset(tmp_path / "data")
    se.run_eval(root, [_Fake()], tmp_path / "o1", "train", max_lines=1, progress_every=0)
    summary = json.loads((tmp_path / "o1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["lines_read"] == 1
    with pytest.raises(ValueError, match="no documents"):
        se.run_eval(root, [_Fake()], tmp_path / "o2", "test_seen")


def test_run_eval_stops_early_when_an_engine_fails_every_line(tmp_path):
    root = _make_dataset(tmp_path / "data")
    for doc in ("inv_d2", "po_d3"):  # enough lines to trip the 5-line guard
        ann = root / "annotations" / f"{doc}.json"
        data = json.loads(ann.read_text())
        data["words"] += [
            _word(10 + i, f"x{i}", [20, 160 + i, 60, 170 + i], f"m{i}", 9 + i) for i in range(4)
        ]
        ann.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="failed on its first"):
        se.run_eval(
            root,
            [_Fake("bad", fail=True)],
            tmp_path / "out",
            "validation",
            progress_every=0,
        )


def test_cli_runs_with_patched_engines(tmp_path, monkeypatch, capsys):
    root = _make_dataset(tmp_path / "data")
    monkeypatch.setattr(se, "build_recognizers", lambda names: [_Fake()])
    code = se.main(
        [
            str(root),
            "--split",
            "train",
            "--out",
            str(tmp_path / "o"),
            "--view",
            "strict",
        ]
    )
    assert code == 0 and "fake" in capsys.readouterr().out


def test_run_eval_add_ltr_writes_visual_order_column(tmp_path):
    root = _make_dataset(tmp_path / "data")
    out = tmp_path / "out"
    se.run_eval(root, [_Fake()], out, "train", progress_every=0, add_ltr=True)
    rows = list(csv.DictReader((out / "lines.csv").open(encoding="utf-8-sig")))
    first = next(r for r in rows if r["image"] == "inv_d1#p0#l01")
    assert first["reference"] == "ab cd" and first["reference_ltr"] == "cd ab"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["add_ltr"] is True
    se.run_eval(root, [_Fake()], tmp_path / "plain", "train", progress_every=0)
    plain = list(csv.DictReader((tmp_path / "plain" / "lines.csv").open(encoding="utf-8-sig")))
    assert "reference_ltr" not in plain[0]


def test_add_ltr_to_existing_csv_without_running_ocr(tmp_path):
    root = _make_dataset(tmp_path / "data")
    se.run_eval(root, [_Fake()], tmp_path / "run", "train", progress_every=0)
    out = tmp_path / "lines_ltr.csv"
    n = se.add_ltr_to_csv(root, tmp_path / "run" / "lines.csv", out)
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert n == len(rows) == 4
    assert {r["reference_ltr"] for r in rows if r["image"].endswith("#l01")} == {"cd ab"}
    assert {r["reference_ltr"] for r in rows if r["image"].endswith("#l02")} == {"Total"}


def test_cli_add_ltr_to_needs_no_split(tmp_path, capsys):
    root = _make_dataset(tmp_path / "data")
    se.run_eval(root, [_Fake()], tmp_path / "run", "train", progress_every=0)
    code = se.main(
        [
            str(root),
            "--add-ltr-to",
            str(tmp_path / "run" / "lines.csv"),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert code == 0 and (tmp_path / "o" / "lines_ltr.csv").exists()
    assert "reference_ltr" in capsys.readouterr().out


def test_cli_requires_split_for_a_normal_run(tmp_path):
    with pytest.raises(SystemExit):
        se.main([str(tmp_path), "--out", str(tmp_path / "o")])

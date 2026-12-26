import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from auditmate import synth_field_eval as sf


def _word(i, text, bbox, line_id, order):
    return {
        "id": f"w{i:03d}",
        "page": 0,
        "text": text,
        "bbox": bbox,
        "script": "ar",
        "block_id": "b01",
        "line_id": line_id,
        "reading_order": order,
        "role": "value",
    }


def _make_dataset(root: Path, docs: int = 6) -> Path:
    (root / "annotations").mkdir(parents=True)
    (root / "images").mkdir()
    splits = {}
    for d in range(docs):
        doc_id = f"inv_d{d}"
        level = "severe" if d % 2 else "clean"
        splits[doc_id] = {
            "split": "validation",
            "transaction_id": "t",
            "template_id": "T1",
            "font_id": "Amiri",
            "name_pool_id": "p",
            "degradation_level": level,
        }
        Image.new("L", (500, 300), 255).save(root / "images" / f"{doc_id}_p0.png")
        words = [
            _word(0, "SI-٢٠٢٦-٠٠٠١١", [300, 20, 460, 50], "l01", 1),
            _word(1, "١٨٬٠٢٢٫٨٣", [300, 60, 420, 90], "l02", 2),
            _word(2, "مؤسسة", [330, 100, 400, 130], "l03", 3),
            _word(3, "النسر", [250, 100, 320, 130], "l03", 4),
            _word(4, "شارع", [330, 140, 400, 170], "l04", 5),  # address on two lines
            _word(5, "الهرم", [330, 180, 400, 210], "l05", 6),
        ]
        fields = {
            "invoice_number": {
                "value": "SI-2026-00011",
                "surface": "SI-٢٠٢٦-٠٠٠١١",
                "word_ids": ["w000"],
            },
            "total": {"value": "18022.83", "surface": "١٨٬٠٢٢٫٨٣", "word_ids": ["w001"]},
            "vendor_name": {
                "value": "مؤسسة النسر",
                "surface": "مؤسسة النسر",
                "word_ids": ["w002", "w003"],
            },
            "vendor_address": {
                "value": "شارع الهرم",
                "surface": "شارع الهرم",
                "word_ids": ["w004", "w005"],
            },
        }
        ann = {
            "doc_id": doc_id,
            "doc_type": "invoice",
            "words": words,
            "fields": fields,
            "pages": [{"page": 0, "width": 500, "height": 300, "image": f"images/{doc_id}_p0.png"}],
        }
        (root / "annotations" / f"{doc_id}.json").write_text(json.dumps(ann), encoding="utf-8")
    (root / "splits.json").write_text(json.dumps({"documents": splits}), encoding="utf-8")
    return root


class _Scripted:
    """Fake recogniser answering from a per-field table keyed by crop width."""

    def __init__(self, name, answers):
        self.name, self._answers = name, answers

    def recognize(self, image):
        return self._answers.get(image.size[0], "")


# crop widths with pad 6: invoice_number 172, total 132, vendor_name 162
W_ID, W_TOTAL, W_NAME = 172, 132, 162


def _perfect():
    return _Scripted("good", {W_ID: "SI-2026-00011", W_TOTAL: "18,022.83", W_NAME: "مؤسسة النسر"})


def _weak():
    return _Scripted("weak", {W_ID: "SI-2026-0001", W_TOTAL: "18,022.83", W_NAME: "النسر مؤسسة"})


def test_iter_field_crops_critical_skips_multiline_and_address(tmp_path):
    root = _make_dataset(tmp_path)
    splits = sf.load_splits(root)
    skipped = sf.Counter()
    crops = list(sf.iter_field_crops(root, ["inv_d0"], splits, skipped=skipped))
    assert [c.field for c in crops] == ["invoice_number", "total", "vendor_name"]
    assert [c.image.size[0] for c in crops] == [W_ID, W_TOTAL, W_NAME]
    assert crops[0].kind == "id" and crops[0].length_class == "short"
    assert crops[2].length_class == "short"  # 11 chars
    everything = sf.Counter()
    allf = list(sf.iter_field_crops(root, ["inv_d0"], splits, "all", skipped=everything))
    assert "vendor_address" not in [c.field for c in allf]
    assert everything["multiline"] == 1 and len(allf) == 3


def test_resolve_fields_presets_and_names():
    assert "total" in sf.resolve_fields("critical")
    assert sf.resolve_fields("all") is None
    assert sf.resolve_fields("total,vendor_name") == ("total", "vendor_name")


def test_iter_field_crops_missing_annotation(tmp_path):
    root = _make_dataset(tmp_path)
    splits = sf.load_splits(root)
    splits["ghost"] = dict(splits["inv_d0"])
    with pytest.raises(FileNotFoundError):
        list(sf.iter_field_crops(root, ["ghost"], splits))
    assert list(sf.iter_field_crops(root, ["ghost"], splits, allow_missing=True)) == []


def test_run_field_eval_outputs_and_metrics(tmp_path):
    root = _make_dataset(tmp_path / "data")
    out = tmp_path / "out"
    path = sf.run_field_eval(root, [_perfect(), _weak()], out, "validation", progress_every=0)
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert set(rows[0]) == set(sf.CSV_COLUMNS) and len(rows) == 6 * 3 * 2
    good = [r for r in rows if r["engine"] == "good"]
    assert all(r["surface_exact"] == "0" for r in good if r["field"] != "vendor_name")
    assert all(r["canonical_exact"] == "1" for r in good)
    weak = {r["field"]: r for r in rows if r["engine"] == "weak" and r["doc_id"] == "inv_d0"}
    assert weak["invoice_number"]["canonical_exact"] == "0"
    assert weak["vendor_name"]["canonical_exact"] == "0"
    assert weak["vendor_name"]["canonical_reordered"] == "1"  # reversed word order
    assert weak["total"]["canonical_exact"] == "1" and weak["total"]["surface_exact"] == "0"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["fields_read"] == 18 and summary["skipped"] == {}
    assert summary["failed_fields"] == {"good": 0, "weak": 0}
    assert summary["self_check_failures"] == 0 and summary["warm_up"] is True


def test_run_field_eval_self_check_flags_unparseable_surface(tmp_path):
    root = _make_dataset(tmp_path / "data", docs=1)
    ann = root / "annotations" / "inv_d0.json"
    data = json.loads(ann.read_text(encoding="utf-8"))
    data["fields"]["total"]["value"] = "99999.99"  # surface no longer matches value
    ann.write_text(json.dumps(data), encoding="utf-8")
    sf.run_field_eval(root, [_perfect()], tmp_path / "o", "validation", progress_every=0)
    summary = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert summary["self_check_failures"] == 1
    assert summary["self_check_examples"][0]["key"] == "inv_d0#total"


def test_run_field_eval_max_fields_levels_and_empty_selection(tmp_path):
    root = _make_dataset(tmp_path / "data")
    sf.run_field_eval(
        root, [_perfect()], tmp_path / "o1", "validation", max_fields=4, progress_every=0
    )
    assert json.loads((tmp_path / "o1" / "summary.json").read_text())["fields_read"] == 4
    sf.run_field_eval(
        root, [_perfect()], tmp_path / "o2", "validation", levels=("clean",), progress_every=0
    )
    assert json.loads((tmp_path / "o2" / "summary.json").read_text())["documents"] == 3
    with pytest.raises(ValueError, match="no documents"):
        sf.run_field_eval(root, [_perfect()], tmp_path / "o3", "no_such_split")


def test_run_field_eval_stops_early_when_an_engine_fails(tmp_path):
    class Broken:
        name = "broken"

        def recognize(self, image):
            raise RuntimeError("boom")  # also on the warm-up call, which is swallowed

    root = _make_dataset(tmp_path / "data")
    with pytest.raises(RuntimeError, match="failed on its first"):
        sf.run_field_eval(root, [Broken()], tmp_path / "o", "validation", progress_every=0)


def test_analyze_fields_cluster_intervals_pairing_and_format(tmp_path):
    root = _make_dataset(tmp_path / "data", docs=12)
    sf.run_field_eval(root, [_perfect(), _weak()], tmp_path / "o", "validation", progress_every=0)
    result = sf.analyze_fields(
        [tmp_path / "o" / "fields.csv"],
        ("all", "field", "length_class"),
        baseline="weak",
        n_boot=150,
        min_items=5,
    )
    assert result["clusters"] == 12 and result["fields"] == 36
    rows = {(r["engine"], r["grouping"], r["group"]): r for r in result["intervals"]}
    assert rows[("good", "all", "all")]["canonical_exact"]["point"] == 1.0
    assert rows[("weak", "field", "invoice_number")]["canonical_exact"]["point"] == 0.0
    assert rows[("weak", "field", "vendor_name")]["canonical_reordered"]["point"] == 1.0
    assert rows[("good", "all", "all")]["ms_per_field"] >= 0
    diff = next(d for d in result["differences"] if d["group"] == "invoice_number")
    assert diff["engine"] == "good" and diff["canonical_exact"]["diff"] == 1.0
    text = sf.format_field_summary(result)
    assert "12 doc_id clusters" in text and "by field" in text and "paired differences" in text
    with pytest.raises(ValueError, match="grouping"):
        sf.analyze_fields([tmp_path / "o" / "fields.csv"], ("bogus",))
    with pytest.raises(ValueError, match="baseline"):
        sf.analyze_fields([tmp_path / "o" / "fields.csv"], baseline="nope", n_boot=20)


def test_load_field_rows_rejects_engine_split_across_files(tmp_path):
    root = _make_dataset(tmp_path / "data", docs=1)
    sf.run_field_eval(root, [_perfect()], tmp_path / "a", "validation", progress_every=0)
    sf.run_field_eval(root, [_perfect()], tmp_path / "b", "validation", progress_every=0)
    with pytest.raises(ValueError, match="appears in both"):
        sf.load_field_rows([tmp_path / "a" / "fields.csv", tmp_path / "b" / "fields.csv"])


def test_cli_run_and_analyze_with_patched_engines(tmp_path, monkeypatch, capsys):
    root = _make_dataset(tmp_path / "data", docs=4)
    monkeypatch.setattr(sf, "build_recognizers", lambda names: [_perfect()])
    code = sf.main(["run", str(root), "--split", "validation", "--out", str(tmp_path / "o")])
    assert code == 0 and "wrote" in capsys.readouterr().out
    out_json = tmp_path / "res.json"
    code = sf.main(
        [
            "analyze",
            str(tmp_path / "o" / "fields.csv"),
            "--n-boot",
            "50",
            "--min-items",
            "2",
            "--json",
            str(out_json),
        ]
    )
    assert code == 0 and "good" in capsys.readouterr().out
    assert '"intervals"' in out_json.read_text(encoding="utf-8")


def test_test_seen_run_is_blocked_without_a_frozen_config(tmp_path):
    from auditmate.gate_a import FrozenError

    root = _make_dataset(tmp_path / "data")
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    splits["documents"]["inv_d0"]["split"] = "test_seen"
    (root / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    with pytest.raises(FrozenError, match="--frozen-config"):
        sf.run_field_eval(root, [_perfect()], tmp_path / "o", "test_seen", progress_every=0)
    assert not (tmp_path / "o" / "fields.csv").exists()


def test_hardware_label_is_recorded_in_csv_and_summary(tmp_path):
    root = _make_dataset(tmp_path / "data", docs=2)
    sf.run_field_eval(root, [_perfect()], tmp_path / "a", "validation", progress_every=0)
    sf.run_field_eval(
        root, [_perfect()], tmp_path / "b", "validation", progress_every=0, hardware="gpu-test"
    )
    cpu = list(csv.DictReader((tmp_path / "a" / "fields.csv").open(encoding="utf-8-sig")))
    gpu = list(csv.DictReader((tmp_path / "b" / "fields.csv").open(encoding="utf-8-sig")))
    assert {r["hardware"] for r in cpu} == {"cpu"} and {r["hardware"] for r in gpu} == {"gpu-test"}
    summary = json.loads((tmp_path / "b" / "summary.json").read_text(encoding="utf-8"))
    assert summary["hardware"] == "gpu-test"


def test_cli_passes_the_hardware_label(tmp_path, monkeypatch):
    root = _make_dataset(tmp_path / "data", docs=2)
    monkeypatch.setattr(sf, "build_recognizers", lambda names: [_perfect()])
    out = tmp_path / "o"
    sf.main(["run", str(root), "--split", "validation", "--out", str(out), "--hardware", "gpu-x"])
    row = next(csv.DictReader((out / "fields.csv").open(encoding="utf-8-sig")))
    assert row["hardware"] == "gpu-x"

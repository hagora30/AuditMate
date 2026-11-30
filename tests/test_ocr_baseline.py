import csv
import io
import json
import zipfile

import pytest
from PIL import Image

from auditmate.ocr_baseline import inspect_source, iter_samples, main, run_baseline


def _png(color=255) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (40, 12), color).save(buf, format="PNG")
    return buf.getvalue()


class _Echo:
    """Fake recogniser that returns a fixed string per call order."""

    def __init__(self, name, outputs):
        self.name, self._outputs, self._i = name, outputs, 0

    def recognize(self, image):
        out = self._outputs[self._i % len(self._outputs)]
        self._i += 1
        if isinstance(out, Exception):
            raise out
        return out


def _zip_with_sidecars(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("test/a.png", _png())
        z.writestr("test/a.txt", "فاتورة ضريبية\n".encode())
        z.writestr("test/b.png", _png())
        z.writestr("test/b.txt", b"Total 10")
        z.writestr("__MACOSX/test/._a.png", b"junk")
    return path


def _zip_with_table(path, fmt):
    rows = [("a.png", "فاتورة"), ("b.png", "Total 10")]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("imgs/a.png", _png())
        z.writestr("imgs/b.png", _png())
        if fmt == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["filename", "text"])
            w.writerows(rows)
            z.writestr("labels.csv", buf.getvalue().encode("utf-8-sig"))
        elif fmt == "json":
            z.writestr("labels.json", json.dumps(dict(rows), ensure_ascii=False).encode("utf-8"))
    return path


def test_sidecar_labels_and_junk_ignored(tmp_path):
    samples = list(iter_samples(_zip_with_sidecars(tmp_path / "t.zip")))
    assert [(s.key, s.reference) for s in samples] == [
        ("test/a.png", "فاتورة ضريبية"),
        ("test/b.png", "Total 10"),
    ]


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_label_table_formats(tmp_path, fmt):
    samples = list(iter_samples(_zip_with_table(tmp_path / "t.zip", fmt)))
    assert {s.key: s.reference for s in samples} == {
        "imgs/a.png": "فاتورة",
        "imgs/b.png": "Total 10",
    }


def test_directory_source_and_limit(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    for stem, text in (("a", "x"), ("b", "y")):
        (root / f"{stem}.png").write_bytes(_png())
        (root / f"{stem}.txt").write_text(text, encoding="utf-8")
    assert len(list(iter_samples(root, limit=1))) == 1


def test_unrecognised_layout_raises_with_guidance(tmp_path):
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as z:
        z.writestr("a.png", _png())
    with pytest.raises(ValueError, match="inspect"):
        list(iter_samples(tmp_path / "t.zip"))


def test_table_with_missing_label_raises(tmp_path):
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as z:
        z.writestr("a.png", _png())
        z.writestr("b.png", _png())
        z.writestr("labels.csv", "filename,text\na.png,hello\n")
    with pytest.raises(ValueError, match="no label"):
        list(iter_samples(tmp_path / "t.zip"))


def test_inspect_reports_structure(tmp_path):
    text = inspect_source(_zip_with_table(tmp_path / "t.zip", "csv"))
    assert "2 files" not in text and "3 files" in text
    assert "labels.csv" in text and "filename,text" in text


def test_run_baseline_scores_by_script_and_records_errors(tmp_path):
    src = _zip_with_sidecars(tmp_path / "t.zip")
    good = _Echo("good", ["فاتورة ضريبية", "Total 10"])
    bad = _Echo("bad", [RuntimeError("boom"), "Total 1O"])
    reports = run_baseline(src, [good, bad], tmp_path / "out", progress_every=0)

    def row(engine, script, view="strict"):
        return next(
            r for r in reports[engine].as_rows() if r["view"] == view and r["script"] == script
        )

    assert row("good", "all")["cer"] == 0.0
    assert row("bad", "arabic")["cer"] == 1.0  # exception scored as empty output
    assert row("bad", "latin")["cer"] == pytest.approx(1 / 8)

    lines = list(csv.DictReader((tmp_path / "out" / "lines.csv").open(encoding="utf-8-sig")))
    assert len(lines) == 4
    assert any(r["error"].startswith("RuntimeError") for r in lines)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["lines_read"] == 2 and set(summary["results"]) == {"good", "bad"}


def test_cli_inspect(tmp_path, capsys):
    assert main(["inspect", str(_zip_with_sidecars(tmp_path / "t.zip"))]) == 0
    assert "test/a.png" in capsys.readouterr().out


def test_json_token_list_sidecar_is_joined_in_stored_order(tmp_path):
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as z:
        z.writestr("t/a.png", _png())
        z.writestr("t/a.txt", json.dumps(["Total", "258.77 ", "الاجمالي"], ensure_ascii=False))
    (sample,) = iter_samples(tmp_path / "t.zip")
    assert sample.reference == "Total 258.77 الاجمالي"

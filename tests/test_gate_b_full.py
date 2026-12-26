import json

import pytest

from auditmate.gate_b_full import prepare_full, split_counts


def test_split_counts_rejects_leakage_and_duplicates():
    a = {"key": "a", "subset": "fit", "transaction_id": "t"}
    b = {"key": "b", "subset": "dev", "transaction_id": "t"}
    with pytest.raises(ValueError, match="leakage"):
        split_counts([a, b])
    with pytest.raises(ValueError, match="duplicate"):
        split_counts([a, a])


def test_prepare_full_keeps_split_and_excludes_long_labels(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    entries = [
        dict(key=k, subset=s, transaction_id=k, label=label, kind="amount", path=f"{k}.png")
        for k, s, label in (("a", "fit", "12.34"), ("b", "dev", "56.78"), ("c", "fit", "x" * 26))
    ]
    for entry in entries:
        (source / entry["path"]).write_bytes(entry["key"].encode())
    (source / "manifest.json").write_text(
        json.dumps({"source_split": "train", "entries": entries}), encoding="utf-8"
    )
    out = tmp_path / "out"
    result = prepare_full(source, out)
    assert result["counts"] == {"fit": 1, "dev": 1}
    assert result["excluded"] == {"fit:over_25_chars": 1}
    assert (out / "fit.txt").read_text(encoding="utf-8").endswith("\t12.34\n")


def test_prepare_excludes_identical_fit_images(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.png").write_bytes(b"same")
    (source / "b.png").write_bytes(b"same")
    (source / "c.png").write_bytes(b"different")
    entries = [
        dict(key=k, subset=s, transaction_id=k, label="12.34", kind="amount", path=f"{k}.png")
        for k, s in (("a", "fit"), ("b", "dev"), ("c", "fit"))
    ]
    (source / "manifest.json").write_text(
        json.dumps({"source_split": "train", "entries": entries}), encoding="utf-8"
    )
    result = prepare_full(source, tmp_path / "out")
    assert result["counts"] == {"fit": 1, "dev": 1}
    assert result["excluded"] == {"fit:image_identical_to_dev": 1}

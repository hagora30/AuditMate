from pathlib import Path

import pytest

from auditmate.gate_b_pilot import prepare_pilot, score_prediction, summarize


def make_export(root: Path) -> None:
    import json

    root.mkdir()
    entries = []
    for subset, n in (("fit", 4), ("dev", 2)):
        for i in range(n):
            key = f"{subset}-{i}"
            path = f"{key}.png"
            (root / path).write_bytes(key.encode())
            entries.append(
                dict(
                    key=key,
                    path=path,
                    subset=subset,
                    transaction_id=key,
                    kind="amount",
                    label="\u0661\u066b\u0662\u0663",
                )
            )
    (root / "manifest.json").write_text(
        json.dumps({"source_split": "train", "entries": entries}), encoding="utf-8"
    )


def test_prepare_is_deterministic_and_transaction_disjoint(tmp_path):
    import json

    source = tmp_path / "source"
    make_export(source)
    a = prepare_pilot(source, tmp_path / "a", count=2)
    b = prepare_pilot(source, tmp_path / "b", count=2)
    assert a == b
    assert a["counts"] == {"fit": 2, "dev": 2}
    assert (tmp_path / "a" / "fit.txt").read_bytes() == (tmp_path / "b" / "fit.txt").read_bytes()
    assert json.loads((tmp_path / "a" / "manifest.json").read_text(encoding="utf-8")) == a
    with pytest.raises(FileExistsError):
        prepare_pilot(source, tmp_path / "a", count=2)


def test_prepare_rejects_transaction_leakage(tmp_path):
    import json

    source = tmp_path / "source"
    make_export(source)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["entries"][-1]["transaction_id"] = "fit-0"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="leakage"):
        prepare_pilot(source, tmp_path / "out", count=2)
    assert not (tmp_path / "out").exists()


def test_comma_diagnostic_does_not_change_numeric_contract():
    score = score_prediction("\u0661\u0662\u066b\u0663\u0664", "\u0661\u0662\u060c\u0663\u0664")
    assert score["numeric_exact"] == 0
    assert score["comma_decimal_diagnostic"] == 1
    assert summarize([score])["cer"] > 0

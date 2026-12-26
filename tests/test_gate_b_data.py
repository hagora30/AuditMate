import json

import pytest
from PIL import Image

from auditmate.gate_b_data import export_training_crops, training_subset


def test_transaction_assignment_is_stable_and_valid():
    assert training_subset("txn1", 42) == training_subset("txn1", 42)
    with pytest.raises(ValueError):
        training_subset("", 42)
    with pytest.raises(ValueError):
        training_subset("txn1", 42, 100)


def test_export_is_train_only_and_groups_transaction_documents(tmp_path):
    root = tmp_path / "dataset"
    (root / "annotations").mkdir(parents=True)
    (root / "images").mkdir()
    splits = {}
    for i in range(20):
        for prefix in ("inv", "po"):
            doc = f"{prefix}{i}"
            splits[doc] = {
                "split": "train",
                "transaction_id": f"txn{i}",
                "degradation_level": "clean",
                "template_id": "T1",
                "font_id": "Amiri",
            }
            ann = {
                "doc_type": "invoice",
                "words": [{"id": "w1", "page": 0, "line_id": "l1", "bbox": [10, 10, 40, 25]}],
                "pages": [{"page": 0, "image": f"images/{doc}.png"}],
                "fields": {"total": {"value": "12.00", "surface": "١٢٫٠٠", "word_ids": ["w1"]}},
            }
            (root / "annotations" / f"{doc}.json").write_text(json.dumps(ann), encoding="utf-8")
            Image.new("L", (60, 40), 255).save(root / "images" / f"{doc}.png")
    splits["held"] = {"split": "test_seen", "transaction_id": "held"}
    (root / "splits.json").write_text(json.dumps({"documents": splits}), encoding="utf-8")
    out = tmp_path / "export"
    manifest = export_training_crops(root, out, seed=42, dev_percent=30)
    assert len(manifest["entries"]) == 40
    groups = {}
    for entry in manifest["entries"]:
        groups.setdefault(entry["transaction_id"], set()).add(entry["subset"])
        assert (out / entry["path"]).is_file()
        assert entry["label"] == "١٢٫٠٠"
    assert all(len(subsets) == 1 for subsets in groups.values())
    assert "held" not in groups
    assert (out / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        export_training_crops(root, out)

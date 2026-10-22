import csv
import json

from auditmate.generator.ie_pools import build_ie_pools, name_key, stripped_key
from auditmate.generator.pools import load_ie_pool, load_pools

HEADER = ["Item_Name", "class", "Brand", "Weight", "Price"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for name, cls, brand in rows:
            writer.writerow([name, cls, brand, "", ""])


def build(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    write_csv(
        train,
        [
            ("حياه مياه معدنيه 1.5لتر", "Water", "حياه"),
            ("Garlic Egyptian 250 g", "Vegetables", "Garlic"),
            ("Milk 1L", "Dairy", "Juhayna"),
            ("Milk 1L", "Dairy", "Juhayna"),  # duplicate inside train
            ("  milk\u00a01l ", "Dairy", "Juhayna"),  # same after normalisation
            ("", "Dairy", "None"),  # empty name
        ],
    )
    write_csv(
        test,
        [
            ("حياه مياه معدنيه 0.5لتر", "Water", "حياه"),  # differs from train only by numbers
            ("Garlic Egyptian 250 g", "Vegetables", "Garlic"),  # identical to a train name
            ("Tea 100 g", "Tea", "Lipton"),  # kept, brand unseen in train
            ("Tea 200 g", "Tea", "Lipton"),  # same as the previous after removing numbers
            ("Cheese Roumy", "Dairy", "Juhayna"),  # kept, brand also in train
            ("Plain rice", "Rice", ""),  # kept, no brand
        ],
    )
    out = tmp_path / "pools"
    return build_ie_pools(train, test, out), out


def test_development_pool_is_deduplicated_and_skips_empty_names(tmp_path):
    meta, out = build(tmp_path)
    items = json.loads((out / "ie_dev.json").read_text(encoding="utf-8"))["items"]
    assert [i["text"] for i in items] == [
        "حياه مياه معدنيه 1.5لتر",
        "Garlic Egyptian 250 g",
        "Milk 1L",
    ]
    assert meta["dev"]["count"] == 3


def test_held_out_pool_excludes_every_development_name(tmp_path):
    _, out = build(tmp_path)
    dev = json.loads((out / "ie_dev.json").read_text(encoding="utf-8"))["items"]
    held = json.loads((out / "ie_heldout.json").read_text(encoding="utf-8"))["items"]
    assert [i["text"] for i in held] == ["Tea 100 g", "Cheese Roumy", "Plain rice"]
    assert not {name_key(i["text"]) for i in dev} & {name_key(i["text"]) for i in held}
    assert not {stripped_key(i["text"]) for i in dev} & {stripped_key(i["text"]) for i in held}


def test_held_out_entries_flag_brand_disjointness(tmp_path):
    _, out = build(tmp_path)
    held = json.loads((out / "ie_heldout.json").read_text(encoding="utf-8"))["items"]
    flags = {i["text"]: i["brand_disjoint"] for i in held}
    assert flags == {"Tea 100 g": True, "Cheese Roumy": False, "Plain rice": True}


def test_metadata_documents_source_licence_and_use(tmp_path):
    meta, out = build(tmp_path)
    for split in ("dev", "heldout"):
        written = json.loads((out / f"ie_{split}.json").read_text(encoding="utf-8"))["_meta"]
        assert written == meta[split]
        assert "abdoelsayed/CORU" in written["source"]
        assert "MIT" in written["licence"] and "source-reported" in written["licence"]
        assert "not verified" in written["licence"]
        assert "not an independent evaluation set" in written["use"]
        assert "Never used as vendors or buyers" in written["use"]
        assert "not committed" in written["use"]


def test_built_pools_load_and_stay_split_specific(tmp_path):
    _, out = build(tmp_path)
    assert [g.id for g in load_ie_pool(out / "ie_dev.json")] == ["G00000", "G00001", "G00002"]
    dev = load_pools("dev", ie_dir=out)
    held = load_pools("heldout", ie_dir=out)
    assert {g.id[0] for g in dev.grocery} == {"G"}
    assert {g.id[0] for g in held.grocery} == {"H"}
    assert not {g.text for g in dev.grocery} & {g.text for g in held.grocery}


def test_pools_without_ie_directory_have_no_grocery():
    assert load_pools("dev").grocery == ()


def test_keys_normalise_whitespace_case_and_numbers():
    assert name_key("  Milk\u00a01L ") == "milk 1l"
    assert stripped_key("Tea 100 g") == stripped_key("Tea 200 g") == "tea g"
    assert stripped_key("مياه ١٥") == "مياه"

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from auditmate.text_norm import normalise_text

REPO = "abdoelsayed/CORU"
LICENCE_NOTE = (
    "MIT as reported on the dataset card; source-reported, not verified against the "
    "authors' own terms. Checked October 2026."
)
USE_NOTE = (
    "Vocabulary and pattern source for product descriptions. The held-out file is a "
    "vocabulary source, not an independent evaluation set. Never used as vendors or buyers. "
    "Derived third-party data: not committed to Git."
)
_NUMBERS = re.compile(r"[0-9\u0660-\u0669.,/]+")


def name_key(name: str) -> str:
    return normalise_text(name).casefold()


def stripped_key(name: str) -> str:
    return " ".join(_NUMBERS.sub(" ", name_key(name)).split())


def _read_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_ie_pools(train_csv: Path, test_csv: Path, out_dir: Path) -> dict[str, dict]:
    """Write ``ie_dev.json`` and ``ie_heldout.json`` into ``out_dir``; return their metadata."""
    train, test = _read_rows(train_csv), _read_rows(test_csv)

    dev_items: list[dict] = []
    dev_exact: set[str] = set()
    dev_stripped: set[str] = set()
    dev_brands: set[str] = set()
    for row in train:
        key = name_key(row["Item_Name"])
        if not key or key in dev_exact:
            continue
        dev_exact.add(key)
        dev_stripped.add(stripped_key(row["Item_Name"]))
        brand = normalise_text(row.get("Brand") or "")
        if brand:
            dev_brands.add(brand.casefold())
        dev_items.append(
            {
                "id": f"G{len(dev_items):05d}",
                "text": normalise_text(row["Item_Name"]),
                "class": normalise_text(row.get("class") or ""),
                "brand": brand,
            }
        )

    held_items: list[dict] = []
    seen_stripped: set[str] = set()
    for row in test:
        key, stripped = name_key(row["Item_Name"]), stripped_key(row["Item_Name"])
        if not key or key in dev_exact or stripped in dev_stripped or stripped in seen_stripped:
            continue
        seen_stripped.add(stripped)
        brand = normalise_text(row.get("Brand") or "")
        held_items.append(
            {
                "id": f"H{len(held_items):05d}",
                "text": normalise_text(row["Item_Name"]),
                "class": normalise_text(row.get("class") or ""),
                "brand": brand,
                "brand_disjoint": (not brand) or brand.casefold() not in dev_brands,
            }
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    for split, items, source in (
        ("dev", dev_items, "IE/train.csv"),
        ("heldout", held_items, "IE/test.csv"),
    ):
        meta[split] = {
            "source": f"{REPO}: {source}",
            "licence": LICENCE_NOTE,
            "use": USE_NOTE,
            "count": len(items),
        }
        payload = {"_meta": meta[split], "items": items}
        (out / f"ie_{split}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return meta

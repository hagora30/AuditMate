from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Literal

Split = Literal["dev", "heldout"]


@dataclass(frozen=True)
class Word:
    ar: str
    en: str


@dataclass(frozen=True)
class LegalForm:
    ar: str
    en_suffix: str


@dataclass(frozen=True)
class Sector:
    key: str
    ar: str
    en: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class BuyerType:
    key: str
    ar: str
    en: str


@dataclass(frozen=True)
class District:
    ar: str
    en: str
    governorate_ar: str
    governorate_en: str


@dataclass(frozen=True)
class Street:
    ar: str
    en: str


@dataclass(frozen=True)
class Unit:
    key: str
    ar: str
    en: str
    integer: bool


@dataclass(frozen=True)
class Product:
    id: str
    category: str
    ar: str
    en: str
    unit: str
    price_egp: tuple[Decimal, Decimal]
    models: tuple[str, ...]


@dataclass(frozen=True)
class GroceryItem:
    id: str
    text: str
    item_class: str
    brand: str


@dataclass(frozen=True)
class Pools:
    split: Split
    version: str
    legal_forms: tuple[LegalForm, ...]
    sectors: tuple[Sector, ...]
    vendor_brands: tuple[Word, ...]
    buyer_brands: tuple[Word, ...]
    buyer_types: tuple[BuyerType, ...]
    districts: tuple[District, ...]
    streets: tuple[Street, ...]
    products: tuple[Product, ...]
    units: dict[str, Unit]
    grocery: tuple[GroceryItem, ...] = ()


@dataclass(frozen=True)
class Entity:
    ar: str
    en: str
    address_ar: str
    address_en: str
    sector: str | None = None


def _read(name: str) -> dict:
    resource = resources.files("auditmate.generator").joinpath("data").joinpath(name)
    with resource.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_ie_pool(path: Path) -> tuple[GroceryItem, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        GroceryItem(id=i["id"], text=i["text"], item_class=i["class"], brand=i["brand"])
        for i in data["items"]
    )


def load_pools(split: Split, ie_dir: Path | None = None) -> Pools:
    """Load the pools of one split; with ``ie_dir`` also the CORU-derived grocery vocabulary."""
    if split not in ("dev", "heldout"):
        raise ValueError(f"unknown split {split!r}")
    words = _read("entity_words.json")
    addresses = _read("addresses.json")
    catalogue = _read("products.json")
    products = tuple(
        Product(
            id=p["id"],
            category=category,
            ar=p["ar"],
            en=p["en"],
            unit=p["unit"],
            price_egp=(Decimal(str(p["price_egp"][0])), Decimal(str(p["price_egp"][1]))),
            models=tuple(p["models"]),
        )
        for category, parts in catalogue["categories"].items()
        for p in parts[split]
    )
    grocery = load_ie_pool(Path(ie_dir) / f"ie_{split}.json") if ie_dir is not None else ()
    return Pools(
        split=split,
        version=words["version"],
        legal_forms=tuple(LegalForm(f["ar"], f["en_suffix"]) for f in words["legal_forms"]),
        sectors=tuple(
            Sector(s["key"], s["ar"], s["en"], tuple(s["categories"])) for s in words["sectors"]
        ),
        vendor_brands=tuple(Word(b["ar"], b["en"]) for b in words["vendor_brands"][split]),
        buyer_brands=tuple(Word(b["ar"], b["en"]) for b in words["buyer_brands"][split]),
        buyer_types=tuple(BuyerType(t["key"], t["ar"], t["en"]) for t in words["buyer_types"]),
        districts=tuple(District(**d) for d in addresses["districts"][split]),
        streets=tuple(Street(**s) for s in addresses["streets"][split]),
        products=products,
        units={k: Unit(k, u["ar"], u["en"], u["integer"]) for k, u in catalogue["units"].items()},
        grocery=grocery,
    )


def pools_digest(pools: Pools) -> str:
    """SHA-256 of the pool content, for dataset manifests (reproducibility)."""
    payload = json.dumps(asdict(pools), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compose_address(rng: random.Random, pools: Pools) -> tuple[str, str]:
    district = rng.choice(pools.districts)
    street = rng.choice(pools.streets)
    number = rng.randint(1, 199)
    street_en = street.en if street.en.startswith("Street") else f"{street.en} St."
    ar = f"{number} شارع {street.ar}، {district.ar}، {district.governorate_ar}"
    en = f"{number} {street_en}, {district.en}, {district.governorate_en}"
    return ar, en


def compose_vendor(rng: random.Random, pools: Pools) -> Entity:
    form = rng.choice(pools.legal_forms)
    brand = rng.choice(pools.vendor_brands)
    sector = rng.choice(pools.sectors)
    address_ar, address_en = compose_address(rng, pools)
    return Entity(
        ar=f"{form.ar} {brand.ar} {sector.ar}",
        en=f"{brand.en} {sector.en} {form.en_suffix}",
        address_ar=address_ar,
        address_en=address_en,
        sector=sector.key,
    )


def compose_buyer(rng: random.Random, pools: Pools) -> Entity:
    kind = rng.choice(pools.buyer_types)
    brand = rng.choice(pools.buyer_brands)
    address_ar, address_en = compose_address(rng, pools)
    return Entity(
        ar=kind.ar.format(b=brand.ar),
        en=kind.en.format(b=brand.en),
        address_ar=address_ar,
        address_en=address_en,
    )

import random
import re

import pytest

from auditmate.generator.pools import (
    compose_address,
    compose_buyer,
    compose_vendor,
    load_pools,
    pools_digest,
)

ARABIC = re.compile("[\u0600-\u06ff]")


@pytest.fixture(scope="module")
def dev():
    return load_pools("dev")


@pytest.fixture(scope="module")
def heldout():
    return load_pools("heldout")


def categories(pools):
    return {p.category for p in pools.products}


def test_both_splits_load_with_content(dev, heldout):
    for pools in (dev, heldout):
        assert pools.legal_forms and pools.sectors and pools.buyer_types
        assert pools.vendor_brands and pools.buyer_brands
        assert pools.districts and pools.streets and pools.products


def test_every_category_is_covered_in_both_splits(dev, heldout):
    expected = {
        "stationery",
        "electronics",
        "cleaning",
        "packaging",
        "building",
        "spare_parts",
        "services",
    }
    assert categories(dev) == categories(heldout) == expected
    for category in expected:
        assert sum(p.category == category for p in dev.products) >= 18
        assert sum(p.category == category for p in heldout.products) >= 7


@pytest.mark.parametrize("attribute", ["vendor_brands", "buyer_brands"])
def test_brand_words_are_disjoint_between_splits(dev, heldout, attribute):
    for field in ("ar", "en"):
        a = {getattr(w, field) for w in getattr(dev, attribute)}
        b = {getattr(w, field) for w in getattr(heldout, attribute)}
        assert not a & b


def test_vendor_and_buyer_brands_never_coincide(dev, heldout):
    for pools in (dev, heldout):
        vendors = {w.ar for w in pools.vendor_brands} | {w.en for w in pools.vendor_brands}
        buyers = {w.ar for w in pools.buyer_brands} | {w.en for w in pools.buyer_brands}
        assert not vendors & buyers
    all_dev = {w.ar for w in dev.vendor_brands + dev.buyer_brands}
    all_held = {w.ar for w in heldout.vendor_brands + heldout.buyer_brands}
    assert not all_dev & all_held


def test_streets_and_districts_are_disjoint_between_splits(dev, heldout):
    assert not {s.ar for s in dev.streets} & {s.ar for s in heldout.streets}
    assert not {s.en for s in dev.streets} & {s.en for s in heldout.streets}
    assert not {d.ar for d in dev.districts} & {d.ar for d in heldout.districts}
    assert not {d.en for d in dev.districts} & {d.en for d in heldout.districts}


def test_products_are_disjoint_between_splits(dev, heldout):
    for field in ("id", "ar", "en"):
        a = {getattr(p, field) for p in dev.products}
        b = {getattr(p, field) for p in heldout.products}
        assert not a & b, field


def test_product_records_are_well_formed(dev, heldout):
    for pools in (dev, heldout):
        ids = [p.id for p in pools.products]
        assert len(ids) == len(set(ids))
        for p in pools.products:
            assert p.unit in pools.units
            low, high = p.price_egp
            assert 0 < low <= high
            assert ARABIC.search(p.ar) and not ARABIC.search(p.en)
            assert p.en.isascii() and all(m.isascii() for m in p.models)
            assert len(set(p.models)) == len(p.models)


def test_units_and_sectors_are_consistent(dev):
    for unit in dev.units.values():
        assert ARABIC.search(unit.ar) and unit.en.isascii()
    for sector in dev.sectors:
        assert sector.categories == ("all",) or set(sector.categories) <= categories(dev)


def test_arabic_and_english_names_use_the_right_script(dev, heldout):
    for pools in (dev, heldout):
        for word in pools.vendor_brands + pools.buyer_brands:
            assert ARABIC.search(word.ar) and word.en.isascii()
        for street in pools.streets:
            assert street.en.isascii()
        for district in pools.districts:
            assert ARABIC.search(district.ar) and district.en.isascii()


def test_composition_is_deterministic_and_varied(dev):
    first = [compose_vendor(random.Random(5), dev) for _ in range(2)]
    assert first[0] == first[1]
    names = {compose_vendor(random.Random(i), dev).en for i in range(60)}
    assert len(names) > 30


def test_held_out_entities_only_use_held_out_words(dev, heldout):
    dev_words = {w.en for w in dev.vendor_brands + dev.buyer_brands}
    held_words = {w.en for w in heldout.vendor_brands + heldout.buyer_brands}
    dev_streets = {s.en for s in dev.streets}
    for i in range(200):
        rng = random.Random(i)
        for entity in (compose_vendor(rng, heldout), compose_buyer(rng, heldout)):
            assert any(word in entity.en for word in held_words)
            assert not any(word in entity.en for word in dev_words - held_words)
            assert not any(f" {street} St." in entity.address_en for street in dev_streets)


def test_address_formats(dev):
    ar, en = compose_address(random.Random(3), dev)
    assert "شارع" in ar and ARABIC.search(ar)
    assert en.isascii() and ("St." in en or "Street" in en)


def test_street_named_like_a_number_is_not_suffixed(heldout):
    streets = [s for s in heldout.streets if s.en.startswith("Street")]
    assert streets, "expected a numbered street in the held-out pool"
    for i in range(300):
        _, en = compose_address(random.Random(i), heldout)
        assert "Street 9 St." not in en


def test_digest_is_stable_and_split_specific(dev, heldout):
    assert pools_digest(dev) == pools_digest(load_pools("dev"))
    assert pools_digest(dev) != pools_digest(heldout)
    assert re.fullmatch("[0-9a-f]{64}", pools_digest(dev))


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        load_pools("validation")

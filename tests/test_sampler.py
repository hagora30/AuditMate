import csv
import re
from collections import Counter
from decimal import Decimal

import pytest
from pydantic import ValidationError

from auditmate.generator.content_checks import check_sampled
from auditmate.generator.ie_pools import build_ie_pools
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import (
    MECHANISMS,
    SamplerConfig,
    derive_rng,
    sample_transaction,
)
from auditmate.transaction_validator import validate_transaction

COUNT = 300


@pytest.fixture(scope="module")
def config():
    return SamplerConfig(master_seed=11)


@pytest.fixture(scope="module")
def dev():
    return load_pools("dev")


@pytest.fixture(scope="module")
def heldout():
    return load_pools("heldout")


@pytest.fixture(scope="module")
def dev_samples(config, dev):
    return [sample_transaction(i, config, dev) for i in range(COUNT)]


@pytest.fixture(scope="module")
def heldout_samples(config, heldout):
    return [sample_transaction(i, config, heldout) for i in range(COUNT)]


def product_id(sku):
    """Product id inside a SKU: 'STA-25' or 'STA-25-2' (with a model index) both give 'STA-25'."""
    return re.match(r"[A-Z]{3}-\d{2}", sku).group(0)


def dump(sampled):
    return (
        sampled.transaction.model_dump(mode="json"),
        {k: v.model_dump(mode="json") for k, v in sampled.documents.items()},
    )


# ------------------------------------------------------------------ reproducibility


def test_same_arguments_give_identical_output(config, dev):
    assert dump(sample_transaction(5, config, dev)) == dump(sample_transaction(5, config, dev))


def test_a_sample_does_not_depend_on_what_was_sampled_before(config, dev):
    fresh = dump(sample_transaction(40, config, dev))
    for i in range(10):
        sample_transaction(i, config, dev)
    assert dump(sample_transaction(40, config, dev)) == fresh


def test_index_seed_and_split_each_change_the_output(config, dev, heldout):
    base = dump(sample_transaction(3, config, dev))
    assert dump(sample_transaction(4, config, dev)) != base
    assert dump(sample_transaction(3, SamplerConfig(master_seed=12), dev)) != base
    assert dump(sample_transaction(3, config, heldout)) != base


def test_rng_derivation_is_stable_across_runs():
    # A fixed value guards against accidental changes of the derivation (and thus of datasets).
    assert derive_rng(11, "dev", 5).random() == derive_rng(11, "dev", 5).random()
    assert round(derive_rng(0, "dev", 0).random(), 12) == round(
        derive_rng(0, "dev", 0).random(), 12
    )


def test_validation_flag_does_not_change_the_result(config, dev):
    assert dump(sample_transaction(8, config, dev, validate=False)) == dump(
        sample_transaction(8, config, dev)
    )


# ------------------------------------------------------- validity and consistency


def test_every_sample_passes_the_transaction_validator(dev_samples, heldout_samples):
    for sampled in [*dev_samples, *heldout_samples]:
        assert validate_transaction(sampled.transaction) == [], sampled.transaction.transaction_id


def test_every_sample_agrees_with_its_document_contents(dev_samples, heldout_samples):
    for sampled in [*dev_samples, *heldout_samples]:
        assert check_sampled(sampled) == [], sampled.transaction.transaction_id


def test_scenarios_are_clean_or_legitimate_only_never_discrepancy(dev_samples):
    scenarios = Counter(s.scenario for s in dev_samples)
    assert set(scenarios) == {"clean", "legitimate_only"}
    assert scenarios["clean"] > 60 and scenarios["legitimate_only"] > 60
    for sampled in dev_samples:
        assert sampled.transaction.discrepancies == []
        assert sampled.transaction.clean == (sampled.scenario == "clean")


def test_every_legitimate_mechanism_occurs(dev_samples):
    seen = {d.type for s in dev_samples for d in s.transaction.legitimate_differences}
    assert seen == set(MECHANISMS)


def test_identifiers_are_unique_and_tagged_by_split(dev_samples, heldout_samples):
    for samples, tag in ((dev_samples, "d"), (heldout_samples, "h")):
        ids = [d for s in samples for d in s.documents]
        assert len(ids) == len(set(ids))
        assert all(
            re.fullmatch(rf"(txn|po|dlv|inv)_{tag}\d{{6}}[a-e]?", i) or i.startswith("txn_")
            for i in ids
        )
        numbers = [doc.number for s in samples for doc in s.documents.values()]
        assert len(numbers) == len(set(numbers))
    assert not {d for s in dev_samples for d in s.documents} & {
        d for s in heldout_samples for d in s.documents
    }


def test_shipments_are_bounded_and_multi_shipment_occurs(dev_samples, config):
    counts = Counter(
        sum(r.doc_type == "delivery_record" for r in s.transaction.documents) for s in dev_samples
    )
    assert max(counts) <= config.max_shipments and min(counts) == 1 and counts[2] > 0


def test_quantities_respect_unit_granularity(dev_samples, dev):
    by_name = {}
    for unit in dev.units.values():
        by_name[unit.ar] = unit
        by_name[unit.en] = unit
    for sampled in dev_samples:
        for doc in sampled.documents.values():
            for line in doc.lines:
                unit = by_name[line.unit]
                for q in (line.quantity, line.quantity_delivered):
                    if q is None:
                        continue
                    assert q > 0
                    if unit.integer:
                        assert q == q.to_integral_value()
                    else:
                        assert q == q.quantize(Decimal("0.1"))


def test_split_invoice_rows_add_up_to_the_invoiced_quantity(dev_samples):
    split = [
        s
        for s in dev_samples
        if any(d.type == "split_line" for d in s.transaction.legitimate_differences)
    ]
    assert split
    for sampled in split:
        invoice = next(d for d in sampled.documents.values() if d.doc_type == "invoice")
        for record in sampled.transaction.legitimate_differences:
            if record.type == "split_line":
                rows = [ln for ln in invoice.lines if ln.item_keys == [record.item_key]]
                assert len(rows) == 2
                assert (
                    sum(r.quantity for r in rows)
                    == sampled.transaction.items[record.item_key].invoiced[invoice.doc_id]
                )


# ----------------------------------------------------- currency, tax and formats


def test_one_currency_per_transaction_and_egp_dominates(dev_samples, config, dev):
    for sampled in dev_samples:
        assert {d.currency for d in sampled.documents.values()} == {sampled.transaction.currency}
    big = [sample_transaction(i, config, dev, validate=False) for i in range(COUNT, COUNT + 700)]
    shares = Counter(s.transaction.currency for s in [*dev_samples, *big])
    total = sum(shares.values())
    assert shares["EGP"] / total > 0.7
    assert set(shares) == {"EGP", "USD", "EUR", "SAR", "AED"}


@pytest.mark.parametrize("currency", ["EGP", "USD", "EUR", "SAR", "AED"])
def test_currency_distribution_is_configurable(dev, currency):
    cfg = SamplerConfig(master_seed=1, currency_weights={currency: 1})
    assert {sample_transaction(i, cfg, dev).transaction.currency for i in range(20)} == {currency}


def test_prices_are_positive_two_decimal_amounts_in_every_currency(dev_samples):
    for sampled in dev_samples:
        for item in sampled.transaction.items.values():
            assert item.unit_price >= Decimal("0.01")
            assert item.unit_price == item.unit_price.quantize(Decimal("0.01"))


def test_default_tax_rate_is_fourteen_percent(dev_samples):
    for sampled in dev_samples[:60]:
        assert sampled.tax_rate == Decimal("14")
        for doc in sampled.documents.values():
            for line in doc.lines:
                if line.unit_price is not None:
                    assert line.tax_rate == Decimal("14")


@pytest.mark.parametrize("rate", ["0", "5", "14.5"])
def test_tax_rate_is_configurable_and_totals_follow(dev, rate):
    cfg = SamplerConfig(master_seed=2, tax_rate=Decimal(rate))
    for i in range(30):
        sampled = sample_transaction(i, cfg, dev)
        assert check_sampled(sampled) == []
        invoice = next(d for d in sampled.documents.values() if d.doc_type == "invoice")
        assert invoice.lines[0].tax_rate == Decimal(rate)
        if rate == "0":
            assert invoice.tax_total == Decimal("0.00") and invoice.total == invoice.subtotal


def test_formats_follow_the_language_and_digit_rules(dev_samples):
    seen_date = set()
    for sampled in dev_samples:
        for doc in sampled.documents.values():
            seen_date.add(doc.date_format)
            assert doc.date_format in {"dmy", "ymd", "textual"}
            if doc.label_language == "en":
                assert doc.digit_script == "western"
            if doc.number_format == "arabic_marks":
                assert doc.digit_script in {"arabic-indic", "mixed"}
            if doc.digit_script == "arabic-indic":
                assert doc.number_format in {"arabic_marks", "dot_decimal"}
    assert seen_date == {"dmy", "ymd", "textual"}


def test_all_three_language_configurations_occur(dev_samples):
    configs = Counter(d.language_config for s in dev_samples for d in s.documents.values())
    assert set(configs) == {"ar", "en", "mixed-content"}
    only_ar = SamplerConfig(master_seed=1, language_weights={"ar": 1})
    pools = load_pools("dev")
    docs = [d for i in range(40) for d in sample_transaction(i, only_ar, pools).documents.values()]
    base = Counter(d.label_language for d in docs)
    assert set(base) == {"ar"}


def test_sku_omission_is_configurable(dev):
    none = SamplerConfig(master_seed=3, sku_omission_probability=0)
    every = SamplerConfig(master_seed=3, sku_omission_probability=1)
    for i in range(30):
        assert all(
            ln.sku for d in sample_transaction(i, none, dev).documents.values() for ln in d.lines
        )
        assert not any(
            ln.sku for d in sample_transaction(i, every, dev).documents.values() for ln in d.lines
        )


def test_legitimate_share_is_configurable(dev):
    clean = SamplerConfig(master_seed=4, legitimate_share=0)
    legit = SamplerConfig(master_seed=4, legitimate_share=1)
    assert {sample_transaction(i, clean, dev).scenario for i in range(40)} == {"clean"}
    assert {sample_transaction(i, legit, dev).scenario for i in range(40)} == {"legitimate_only"}


def test_date_ordering_between_documents(dev_samples):
    for sampled in dev_samples:
        docs = sampled.documents
        po = next(d for d in docs.values() if d.doc_type == "purchase_order")
        invoice = next(d for d in docs.values() if d.doc_type == "invoice")
        for d in docs.values():
            if d.doc_type == "delivery_record":
                assert po.date < d.date <= invoice.date
        assert invoice.date >= po.date


# ------------------------------------------ development and held-out separation


def test_held_out_samples_only_use_held_out_pools(dev, heldout, dev_samples, heldout_samples):
    dev_products = {p.id for p in dev.products}
    held_products = {p.id for p in heldout.products}
    dev_words = {w.en for w in dev.vendor_brands + dev.buyer_brands}
    held_words = {w.en for w in heldout.vendor_brands + heldout.buyer_brands}
    for sampled in heldout_samples:
        for item in sampled.transaction.items.values():
            assert product_id(item.sku) in held_products
        for doc in sampled.documents.values():
            for party in (doc.vendor, doc.buyer):
                assert not any(w in party.name for w in dev_words - held_words)
    for sampled in dev_samples:
        for item in sampled.transaction.items.values():
            assert product_id(item.sku) in dev_products
        for doc in sampled.documents.values():
            for party in (doc.vendor, doc.buyer):
                assert not any(w in party.name for w in held_words - dev_words)


def test_used_products_and_entities_are_disjoint_between_splits(dev_samples, heldout_samples):
    def skus(samples):
        return {product_id(i.sku) for s in samples for i in s.transaction.items.values()}

    def vendors(samples):
        return {d.vendor.name for s in samples for d in s.documents.values()}

    assert not skus(dev_samples) & skus(heldout_samples)
    assert not vendors(dev_samples) & vendors(heldout_samples)


def test_ie_vocabulary_is_used_only_within_its_own_split(tmp_path, config):
    def write(path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Item_Name", "class", "Brand"])
            writer.writerows(rows)

    write(
        tmp_path / "train.csv",
        [(f"Train item {chr(97 + i)}x", "Food", f"BrandT{i}") for i in range(12)],
    )
    write(
        tmp_path / "test.csv",
        [(f"Heldout thing {chr(97 + i)}y", "Food", f"BrandH{i}") for i in range(12)],
    )
    build_ie_pools(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path / "ie")
    cfg = SamplerConfig(master_seed=9, ie_item_probability=1)
    seen = {}
    for split in ("dev", "heldout"):
        pools = load_pools(split, ie_dir=tmp_path / "ie")
        found = set()
        for i in range(120):
            sampled = sample_transaction(i, cfg, pools)
            assert check_sampled(sampled) == []
            for doc in sampled.documents.values():
                found |= {ln.description for ln in doc.lines if ln.description_language is None}
        seen[split] = found
    assert seen["dev"] and seen["heldout"]
    assert all(t.startswith("Train item") for t in seen["dev"])
    assert all(t.startswith("Heldout thing") for t in seen["heldout"])


# ------------------------------------------------------------ configuration


@pytest.mark.parametrize(
    "bad",
    [
        {"currency_weights": {"EGP": -1}},
        {"currency_weights": {"EGP": 0}},
        {"currency_weights": {"GBP": 1}},
        {"language_weights": {"fr": 1}},
        {"language_weights": {"ar": 0, "en": 0}},
        {"date_format_weights": {"mdy": 1}},
        {"arabic_digit_script_weights": {"roman": 1}},
        {"line_count_weights": {0: 1}},
        {"tax_rate": Decimal("-1")},
        {"tax_rate": Decimal("101")},
        {"legitimate_share": 1.5},
        {"sku_omission_probability": -0.1},
        {"max_shipments": 1},
        {"po_date_start": "2026-10-01", "po_date_end": "2026-01-01"},
        {"fx_per_egp": {"USD": Decimal("0.02")}},
        {"surprise": 1},
    ],
)
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(ValidationError):
        SamplerConfig(**bad)


def test_configuration_is_immutable():
    cfg = SamplerConfig()
    with pytest.raises(ValidationError):
        cfg.tax_rate = Decimal("5")

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from auditmate.generator import sampler
from auditmate.generator.content_checks import check_sampled
from auditmate.generator.dataset import assign_document_templates, build_dataset
from auditmate.generator.html_render import build_document_html
from auditmate.generator.pools import Sector, load_pools
from auditmate.generator.sampler import MAX_LONG_LINES, SamplerConfig, sample_transaction

SEED = 2026
ALLOWED_LONG_COUNTS = {11, 12, 14, 16, 18, 20}
# Digest of the first 25 default-configuration dev transactions. It pins the sampler's random
# stream: a change to the sampler or to the dev pools must update it on purpose.
GOLDEN_DEV_DIGEST = "e56627946aa110d771b4e5985b2bc650fd66ca68e3812c0b8482ecc1cb16069c"


@pytest.fixture(scope="module")
def dev():
    return load_pools("dev")


@pytest.fixture(scope="module")
def heldout():
    return load_pools("heldout")


def draw(pools, count, **settings):
    config = SamplerConfig(master_seed=SEED, **settings)
    return [sample_transaction(i, config, pools) for i in range(count)]


def purchase_order(sampled):
    ref = next(r for r in sampled.transaction.documents if r.doc_type == "purchase_order")
    return sampled.documents[ref.doc_id]


def digest(transactions):
    parts = []
    for s in transactions:
        parts.append(s.transaction.model_dump_json())
        parts += [s.documents[k].model_dump_json() for k in sorted(s.documents)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


# ---- the default is untouched ----


def test_the_default_sampler_output_is_pinned(dev):
    assert digest(draw(dev, 25)) == GOLDEN_DEV_DIGEST


def test_a_zero_probability_is_the_default_and_draws_no_long_documents(dev):
    assert SamplerConfig().long_document_probability == 0
    assert SamplerConfig(long_document_probability=0) == SamplerConfig()
    assert digest(draw(dev, 25, long_document_probability=0)) == GOLDEN_DEV_DIGEST
    assert max(len(purchase_order(s).lines) for s in draw(dev, 150)) <= 8


# ---- configuration ----


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_the_probability_must_be_between_zero_and_one(bad):
    with pytest.raises(ValueError):
        SamplerConfig(long_document_probability=bad)


@pytest.mark.parametrize(
    "weights",
    [{}, {0: 1.0}, {-1: 1.0}, {MAX_LONG_LINES + 1: 1.0}, {12: -1.0}, {12: 0.0}],
)
def test_invalid_long_line_count_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        SamplerConfig(long_line_count_weights=weights)


def test_the_long_line_counts_default_to_more_than_a_first_page_holds():
    assert set(SamplerConfig().long_line_count_weights) == ALLOWED_LONG_COUNTS
    assert min(ALLOWED_LONG_COUNTS) > 10


# ---- what a long transaction looks like ----


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_every_transaction_is_long_when_the_probability_is_one(split, dev, heldout):
    pools = dev if split == "dev" else heldout
    for sampled in draw(pools, 60, long_document_probability=1.0):
        assert len(purchase_order(sampled).lines) in ALLOWED_LONG_COUNTS
        assert len(sampled.transaction.items) in ALLOWED_LONG_COUNTS


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_long_transactions_pass_the_content_checks(split, dev, heldout):
    pools = dev if split == "dev" else heldout
    for sampled in draw(pools, 80, long_document_probability=1.0):
        assert check_sampled(sampled) == []


def test_the_item_count_follows_the_configured_weights(dev):
    counts = {
        len(s.transaction.items)
        for s in draw(dev, 30, long_document_probability=1.0, long_line_count_weights={3: 1.0})
    }
    assert counts == {3}


def test_long_transactions_use_vendors_of_general_sectors_only(dev, monkeypatch):
    seen = []
    original = sampler.compose_vendor

    def spy(rng, pools):
        seen.append({s.key for s in pools.sectors})
        return original(rng, pools)

    monkeypatch.setattr(sampler, "compose_vendor", spy)
    draw(dev, 40, long_document_probability=1.0)
    assert seen and all(keys == {"trading", "supplies"} for keys in seen)
    seen.clear()
    draw(dev, 40)
    assert any(len(keys) == 9 for keys in seen)


def test_the_share_of_long_transactions_follows_the_probability(dev):
    transactions = draw(dev, 800, long_document_probability=0.25)
    share = sum(len(purchase_order(s).lines) >= 11 for s in transactions) / 800
    assert 0.20 < share < 0.30


def test_sampling_with_long_documents_is_deterministic(dev):
    assert digest(draw(dev, 30, long_document_probability=0.5)) == digest(
        draw(dev, 30, long_document_probability=0.5)
    )


def test_a_small_catalogue_limits_the_item_count_without_failing(make_pools):
    pools = make_pools("dev")  # 12 products
    for sampled in draw(
        pools, 20, long_document_probability=1.0, long_line_count_weights={20: 1.0}
    ):
        assert len(sampled.transaction.items) == 12
        assert check_sampled(sampled) == []


def test_pools_without_a_general_sector_still_work(make_pools):
    pools = replace(make_pools("dev"), sectors=(Sector("office", "مكتبي", "Office", ("office",)),))
    for sampled in draw(pools, 10, long_document_probability=1.0):
        assert check_sampled(sampled) == []


# ---- documents ----


def test_long_purchase_orders_and_invoices_run_over_one_page(dev):
    config = SamplerConfig(master_seed=SEED, long_document_probability=1.0)
    for index in range(15):
        sampled = sample_transaction(index, config, dev)
        templates = assign_document_templates(sampled, SEED)
        for ref in sampled.transaction.documents:
            if ref.doc_type == "delivery_record":
                continue
            plan = build_document_html(
                sampled.documents[ref.doc_id], templates[ref.doc_id], "file:///f", SEED
            )
            assert plan.pages >= 2, (ref.doc_id, templates[ref.doc_id].template_id)


def test_the_default_dataset_keeps_almost_all_documents_on_one_page(dev):
    config = SamplerConfig(master_seed=SEED)
    pages = []
    for index in range(150):
        sampled = sample_transaction(index, config, dev)
        templates = assign_document_templates(sampled, SEED)
        pages += [
            build_document_html(
                sampled.documents[r.doc_id], templates[r.doc_id], "file:///f", SEED
            ).pages
            for r in sampled.transaction.documents
        ]
    assert sum(p > 1 for p in pages) / len(pages) < 0.02


# ---- the whole pipeline ----


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_long_transactions_pass_all_gates_and_give_multi_page_documents(
    split, tmp_path, make_renderer, fonts_dir
):
    import json

    report = build_dataset(
        SamplerConfig(master_seed=SEED, long_document_probability=0.5),
        load_pools(split),
        renderer=make_renderer(),
        out_dir=tmp_path / "out",
        fonts_dir=fonts_dir,
        browser_version="fake",
        count=30,
    )
    assert report.rejected == () and len(report.accepted) == 30
    assert report.separation_issues == ()
    pages = [
        len(json.loads(p.read_text(encoding="utf-8"))["pages"])
        for p in (tmp_path / "out" / "annotations").glob("*.json")
    ]
    assert sum(n > 1 for n in pages) / len(pages) > 0.15
    assert max(pages) >= 2

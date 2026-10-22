import dataclasses
import datetime as dt
from decimal import Decimal

import pytest

from auditmate.generator.content_checks import check_sampled, detected_legitimate
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.transaction import Discrepancy


@pytest.fixture(scope="module")
def pools():
    return load_pools("dev")


def find(pools, predicate, limit=400, **config):
    cfg = SamplerConfig(master_seed=21, **config)
    for i in range(limit):
        sampled = sample_transaction(i, cfg, pools)
        if predicate(sampled):
            return sampled
    raise AssertionError("no sample satisfies the predicate")


def of_type(sampled, doc_type):
    return next(d for d in sampled.documents.values() if d.doc_type == doc_type)


def with_doc(sampled, doc):
    return dataclasses.replace(sampled, documents={**sampled.documents, doc.doc_id: doc})


def codes(sampled):
    return {issue.code for issue in check_sampled(sampled)}


@pytest.fixture(scope="module")
def clean(pools):
    return find(pools, lambda s: s.scenario == "clean" and len(s.transaction.items) >= 2)


@pytest.fixture(scope="module")
def legit(pools):
    return find(pools, lambda s: s.scenario == "legitimate_only")


def edit_line(doc, index, **changes):
    lines = list(doc.lines)
    lines[index] = lines[index].model_copy(update=changes)
    return doc.model_copy(update={"lines": lines})


def test_untouched_samples_have_no_issues(clean, legit):
    assert check_sampled(clean) == [] and check_sampled(legit) == []


def test_changed_invoiced_quantity_is_detected(clean):
    invoice = of_type(clean, "invoice")
    tampered = edit_line(invoice, 0, quantity=invoice.lines[0].quantity + 1)
    assert "INVOICED_QUANTITY" in codes(with_doc(clean, tampered))


def test_changed_ordered_quantity_is_detected(clean):
    po = of_type(clean, "purchase_order")
    tampered = edit_line(po, 0, quantity=po.lines[0].quantity + 1)
    assert "PO_QUANTITY" in codes(with_doc(clean, tampered))


def test_changed_delivered_quantity_is_detected(clean):
    delivery = of_type(clean, "delivery_record")
    tampered = edit_line(delivery, 0, quantity_delivered=delivery.lines[0].quantity_delivered + 1)
    assert "DELIVERED_QUANTITY" in codes(with_doc(clean, tampered))


def test_changed_unit_price_is_detected(clean):
    invoice = of_type(clean, "invoice")
    tampered = edit_line(invoice, 0, unit_price=invoice.lines[0].unit_price + Decimal("0.01"))
    assert "UNIT_PRICE" in codes(with_doc(clean, tampered))


def test_changed_line_total_is_detected(clean):
    invoice = of_type(clean, "invoice")
    tampered = edit_line(invoice, 0, line_total=invoice.lines[0].line_total + Decimal("0.01"))
    assert "LINE_TOTAL" in codes(with_doc(clean, tampered))


def test_changed_tax_rate_on_a_line_is_detected(clean):
    invoice = of_type(clean, "invoice")
    assert "TAX_RATE" in codes(with_doc(clean, edit_line(invoice, 0, tax_rate=Decimal("15"))))


@pytest.mark.parametrize("field", ["subtotal", "tax_total", "total"])
def test_changed_totals_are_detected(clean, field):
    invoice = of_type(clean, "invoice")
    value = getattr(invoice, field) + Decimal("0.01")
    assert "TOTALS" in codes(with_doc(clean, invoice.model_copy(update={field: value})))


def test_a_different_currency_on_one_document_is_detected(clean):
    invoice = of_type(clean, "invoice")
    other = "USD" if invoice.currency != "USD" else "EUR"
    assert "CURRENCY" in codes(with_doc(clean, invoice.model_copy(update={"currency": other})))


def test_an_unknown_vendor_name_is_detected(clean):
    invoice = of_type(clean, "invoice")
    vendor = invoice.vendor.model_copy(update={"name": "Somebody Else Ltd."})
    assert "VENDOR_NAME" in codes(with_doc(clean, invoice.model_copy(update={"vendor": vendor})))


def test_a_wrong_sku_is_detected(pools):
    sampled = find(
        pools, lambda s: of_type(s, "invoice").lines[0].sku is not None, sku_omission_probability=0
    )
    invoice = of_type(sampled, "invoice")
    assert "SKU" in codes(with_doc(sampled, edit_line(invoice, 0, sku="WRONG-1")))


def test_an_unknown_item_key_is_detected(clean):
    invoice = of_type(clean, "invoice")
    assert "UNKNOWN_ITEM_KEY" in codes(
        with_doc(clean, edit_line(invoice, 0, item_keys=["item_99"]))
    )


def test_date_problems_are_detected(clean):
    invoice = of_type(clean, "invoice")
    po = of_type(clean, "purchase_order")
    early = invoice.model_copy(update={"date": po.date - dt.timedelta(days=1)})
    assert "DATES" in codes(with_doc(clean, early))
    delivery = of_type(clean, "delivery_record")
    late = delivery.model_copy(update={"date": invoice.date + dt.timedelta(days=1)})
    assert "DATES" in codes(with_doc(clean, late))


def test_an_injected_discrepancy_is_refused(clean):
    d = Discrepancy(
        id="d1",
        type="price_differs_from_po",
        document=of_type(clean, "invoice").doc_id,
        location="line_items[0].cells.unit_price",
        item_key="item_01",
        true_value="1",
        document_value="2",
    )
    txn = clean.transaction.model_copy(update={"discrepancies": [d]})
    assert "DISCREPANCY" in codes(dataclasses.replace(clean, transaction=txn))


def test_missing_or_extra_contents_are_detected(clean):
    documents = dict(clean.documents)
    documents.pop(of_type(clean, "invoice").doc_id)
    assert codes(dataclasses.replace(clean, documents=documents)) == {"DOCUMENT_SET"}


def test_overdelivery_and_overinvoicing_are_rejected(clean):
    items = dict(clean.transaction.items)
    key, item = next(iter(items.items()))
    dlv = next(iter(item.delivered))
    bigger = {**item.delivered, dlv: item.delivered[dlv] + 1}
    txn = clean.transaction.model_copy(
        update={"items": {**items, key: item.model_copy(update={"delivered": bigger})}}
    )
    assert "QUANTITY_RULE" in codes(dataclasses.replace(clean, transaction=txn))


def test_unrecorded_or_spurious_legitimate_differences_are_detected(legit, clean):
    txn = legit.transaction.model_copy(update={"legitimate_differences": [], "clean": True})
    assert "LEGITIMATE_RECORDS" in codes(dataclasses.replace(legit, transaction=txn))
    record = legit.transaction.legitimate_differences[0].model_copy(
        update={"type": "unit_conversion", "item_key": "item_01"}
    )
    spurious = clean.transaction.model_copy(
        update={"legitimate_differences": [record], "clean": False}
    )
    assert "LEGITIMATE_RECORDS" in codes(dataclasses.replace(clean, transaction=spurious))


def test_detection_matches_the_records_on_every_mechanism(pools):
    cfg = SamplerConfig(master_seed=33, legitimate_share=1)
    seen = set()
    for i in range(300):
        sampled = sample_transaction(i, cfg, pools)
        recorded = {(d.type, d.item_key) for d in sampled.transaction.legitimate_differences}
        assert detected_legitimate(sampled) == recorded
        seen |= {t for t, _ in recorded}
    assert len(seen) == 6

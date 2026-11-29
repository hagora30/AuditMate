import random
import re
from html.parser import HTMLParser

import pytest

from auditmate.annotation import COLUMN_KINDS, FIELD_KINDS, HEADER_FIELDS, LINE_COLUMNS
from auditmate.generator.content import DocLine
from auditmate.generator.html_render import PAGE_HEIGHT, PAGE_WIDTH, build_document_html
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.generator.surface import (
    canonical_amount,
    canonical_quantity,
    document_groups_thousands,
)
from auditmate.generator.templates import REGISTRY, assign_templates, get_template, templates_for
from auditmate.validator import compare_values

FONT_URI = "file:///C:/Projects/AuditMate/assets/fonts"


class Spans(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.texts, self.pages, self.blocks = [], [], [], []
        self._open = None
        self._page = None
        self._block = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "div" and "data-page" in a:
            self._page = int(a["data-page"])
        if "data-block" in a:
            self._block = a["data-block"]
        if tag == "span" and a.get("class") == "w":
            self._open = a["data-id"]
            self.ids.append(self._open)
            self.pages.append(self._page)
            self.blocks.append(self._block)

    def handle_data(self, data):
        if self._open is not None:
            self.texts.append(data)
            self._open = None


def parse(plan):
    spans = Spans()
    spans.feed(plan.html)
    return spans


@pytest.fixture(scope="module")
def samples():
    cfg = SamplerConfig(master_seed=5)
    out = []
    for split in ("dev", "heldout"):
        pools = load_pools(split)
        out += [sample_transaction(i, cfg, pools) for i in range(40)]
    return out


def all_plans(samples):
    for sampled in samples:
        po_t, vendor_t = assign_templates(random.Random(sampled.index), sampled.split)
        for doc in sampled.documents.values():
            template = po_t if doc.doc_type == "purchase_order" else vendor_t
            yield doc, template, build_document_html(doc, template, FONT_URI, 5)


def every_template_plans(samples):
    for sampled in samples[:25]:
        for doc in sampled.documents.values():
            for template in REGISTRY:
                yield doc, template, build_document_html(doc, template, FONT_URI, 5)


def test_dom_order_is_logical_reading_order_with_sequential_unique_ids(samples):
    for doc, template, plan in every_template_plans(samples):
        spans = parse(plan)
        assert spans.ids == [w.id for w in plan.words], (doc.doc_id, template.template_id)
        assert spans.texts == [w.text for w in plan.words]
        assert spans.ids == [f"w{i:04d}" for i in range(len(spans.ids))]


def test_words_are_whitespace_free_tokens(samples):
    for _, _, plan in all_plans(samples):
        for word in plan.words:
            assert word.text and word.text == word.text.strip() and " " not in word.text
            assert word.script in {"ar", "latin", "digits", "mixed"}
            assert word.role in {"value", "label", "other"}


def test_page_attribute_of_every_word_matches_its_page_container(samples):
    for _, _, plan in all_plans(samples):
        spans = parse(plan)
        assert spans.pages == [w.page for w in plan.words]
        assert max(spans.pages) == plan.pages - 1


def test_field_surfaces_are_exactly_their_words_joined(samples):
    by_id = {}
    for _, _, plan in all_plans(samples):
        by_id = {w.id: w for w in plan.words}
        for name, f in plan.fields.items():
            assert " ".join(by_id[i].text for i in f.word_ids) == f.surface, name
            assert all(
                by_id[i].kind == ("field", name) and by_id[i].role == "value" for i in f.word_ids
            )
        for row in plan.rows:
            for column, f in row.cells.items():
                assert " ".join(by_id[i].text for i in f.word_ids) == f.surface
                assert all(by_id[i].kind == ("cell", row.row, column) for i in f.word_ids)


def test_every_surface_reads_back_to_its_canonical_value(samples):
    for doc, _, plan in all_plans(samples):
        formats = {"number_format": doc.number_format, "date_format": doc.date_format}
        for name, f in plan.fields.items():
            assert compare_values(FIELD_KINDS[name], f.value, f.surface, **formats) == "match", (
                doc.doc_id,
                name,
                f,
            )
        for row in plan.rows:
            for column, f in row.cells.items():
                assert (
                    compare_values(COLUMN_KINDS[column], f.value, f.surface, **formats) == "match"
                ), (doc.doc_id, column, f)


def test_canonical_values_equal_the_document_content(samples):
    for doc, _, plan in all_plans(samples):
        number_field = {
            "invoice": "invoice_number",
            "purchase_order": "po_number",
            "delivery_record": "delivery_number",
        }[doc.doc_type]
        assert plan.fields[number_field].value == doc.number
        if doc.doc_type != "delivery_record":
            assert plan.fields["total"].value == canonical_amount(doc.total)
            assert plan.fields["currency"].value == doc.currency
        if doc.doc_type == "invoice":
            assert plan.fields["subtotal"].value == canonical_amount(doc.subtotal)
            assert plan.fields["tax_total"].value == canonical_amount(doc.tax_total)
            assert plan.fields["vendor_name"].value == doc.vendor.name
            assert plan.fields["buyer_address"].value == doc.buyer.address
        assert plan.fields["vendor_name"].value == doc.vendor.name
        assert plan.fields["buyer_name"].value == doc.buyer.name


def test_optional_fields_appear_only_when_the_content_has_them(samples):
    for doc, _, plan in all_plans(samples):
        assert set(plan.fields) <= HEADER_FIELDS[doc.doc_type]
        if doc.doc_type == "invoice":
            assert ("due_date" in plan.fields) == (doc.due_date is not None)
            assert ("po_number" in plan.fields) == (doc.po_number is not None)
        if doc.doc_type == "delivery_record":
            assert "invoice_number" not in plan.fields and "po_number" in plan.fields
        if doc.doc_type == "purchase_order":
            assert {"po_number", "po_date", "requested_delivery_date", "total", "currency"} <= set(
                plan.fields
            )


def test_rows_mirror_the_content_lines(samples):
    for doc, template, plan in every_template_plans(samples):
        assert [r.row for r in plan.rows] == list(range(len(doc.lines)))
        for row, line in zip(plan.rows, doc.lines, strict=True):
            assert row.line_keys == tuple(line.item_keys)
            assert set(row.cells) <= LINE_COLUMNS[doc.doc_type]
            assert row.cells["description"].value == line.description
            assert ("sku" in row.cells) == (line.sku is not None and "sku" in _columns_of(template))
            if doc.doc_type == "delivery_record":
                assert not {"unit_price", "line_total", "tax_rate"} & set(row.cells)
                assert row.cells["quantity_delivered"].value == canonical_quantity(
                    line.quantity_delivered
                )
                assert ("quantity" in row.cells) == (line.quantity is not None)
            else:
                assert row.cells["line_total"].value == canonical_amount(line.line_total)
                assert row.cells["unit_price"].value == canonical_amount(line.unit_price)
                assert row.cells["quantity"].value == canonical_quantity(line.quantity)


def _columns_of(template):
    return {"standard": {"sku"}, "price_first": {"sku"}, "compact": set()}[template.columns]


def test_tax_rate_column_follows_the_template(samples):
    for doc, template, plan in every_template_plans(samples):
        has = any("tax_rate" in r.cells for r in plan.rows)
        assert has == (template.tax_column and doc.doc_type != "delivery_record")
        for row in plan.rows:
            if "tax_rate" in row.cells:
                assert row.cells["tax_rate"].value == canonical_quantity(
                    doc.lines[row.row].tax_rate
                )


def test_direction_follows_the_label_language(samples):
    for doc, _, plan in all_plans(samples):
        expected = "rtl" if doc.label_language == "ar" else "ltr"
        assert plan.direction == expected
        assert f'dir="{expected}"' in plan.html and f'lang="{doc.label_language}"' in plan.html


def test_label_words_come_from_the_printed_labels(samples):
    from auditmate.generator.labels import LABELS

    for doc, _, plan in all_plans(samples):
        vocabulary = {t for text in LABELS[doc.label_language].values() for t in text.split()}
        for word in plan.words:
            if word.role == "label":
                assert word.text in vocabulary


def test_only_value_words_carry_a_field_or_cell_kind(samples):
    for _, _, plan in all_plans(samples):
        for word in plan.words:
            assert (word.kind is not None) == (word.role == "value")


def test_same_inputs_give_identical_html_and_the_seed_changes_surfaces(samples):
    doc = next(iter(samples[0].documents.values()))
    t = REGISTRY[0]
    a = build_document_html(doc, t, FONT_URI, 5)
    assert a.html == build_document_html(doc, t, FONT_URI, 5).html
    variants = {build_document_html(doc, t, FONT_URI, s).html for s in range(8)}
    assert len(variants) > 1


def test_font_faces_point_at_the_template_family(samples):
    doc = next(iter(samples[0].documents.values()))
    for template in REGISTRY:
        html = build_document_html(doc, template, FONT_URI, 0).html
        family = template.font
        assert f"{FONT_URI}/{family}/{family}-Regular.ttf" in html
        assert f"{FONT_URI}/{family}/{family}-Bold.ttf" in html
    assert "Cairo-Regular.ttf" in build_document_html(doc, get_template("T5"), FONT_URI, 0).html
    assert "Cairo" not in build_document_html(doc, get_template("T1"), FONT_URI, 0).html


def test_page_geometry_constants_match_the_spike():
    assert (PAGE_WIDTH, PAGE_HEIGHT) == (794, 1123)


def long_document(samples, count):
    doc = next(d for s in samples for d in s.documents.values() if d.doc_type == "invoice")
    lines = [
        doc.lines[0].model_copy(update={"description": f"Line item {i}"}) for i in range(count)
    ]
    return doc.model_copy(update={"lines": lines})


@pytest.mark.parametrize("template_id", ["T1", "T2", "T5"])
def test_long_documents_paginate_with_repeated_headers_and_totals_on_the_last_page(
    samples, template_id
):
    template = get_template(template_id)
    count = template.rows_first + template.rows_next + 3
    doc = long_document(samples, count)
    plan = build_document_html(doc, template, FONT_URI, 1)
    assert plan.pages == 3
    assert [r.page for r in plan.rows].count(0) == template.rows_first
    assert [r.page for r in plan.rows].count(1) == template.rows_next
    assert [r.page for r in plan.rows].count(2) == 3
    assert [r.row for r in plan.rows] == list(range(count))
    assert plan.html.count("<thead>") == 3
    spans = parse(plan)
    assert spans.ids == [w.id for w in plan.words] and len(set(spans.ids)) == len(spans.ids)
    totals_pages = {
        w.page for w in plan.words if w.kind in {("field", "total"), ("field", "subtotal")}
    }
    assert totals_pages == {2}
    header_pages = {w.page for w in plan.words if w.kind == ("field", "invoice_number")}
    assert header_pages == {0}
    labels_per_page = [
        sum(1 for w in plan.words if w.page == p and w.role == "label") for p in range(3)
    ]
    assert labels_per_page[1] > 0 and labels_per_page[2] > 0


def test_text_is_escaped_in_html_but_kept_verbatim_in_words(samples):
    doc = next(d for s in samples for d in s.documents.values() if d.doc_type == "invoice")
    tricky = doc.lines[0].model_copy(update={"description": 'A&B <C> "q"'})
    plan = build_document_html(
        doc.model_copy(update={"lines": [tricky, *doc.lines[1:]]}), REGISTRY[0], FONT_URI, 0
    )
    assert "A&amp;B" in plan.html and "&lt;C&gt;" in plan.html and "<C>" not in plan.html
    assert parse(plan).texts == [w.text for w in plan.words]
    assert plan.rows[0].cells["description"].surface == 'A&B <C> "q"'


def test_empty_sku_leaves_an_empty_cell_and_no_words(samples):
    doc = next(d for s in samples for d in s.documents.values() if d.doc_type == "invoice")
    line = doc.lines[0].model_copy(update={"sku": None})
    plan = build_document_html(
        doc.model_copy(update={"lines": [line, *doc.lines[1:]]}), get_template("T1"), FONT_URI, 0
    )
    assert "sku" not in plan.rows[0].cells
    assert re.search(r"<td></td>", plan.html)


def test_held_out_split_documents_use_held_out_templates(samples):
    for sampled in samples:
        po_t, vendor_t = assign_templates(random.Random(sampled.index), sampled.split)
        allowed = {t.template_id for t in templates_for(sampled.split)}
        assert {po_t.template_id, vendor_t.template_id} <= allowed


def test_doc_line_model_is_unchanged_by_rendering(samples):
    doc = next(iter(samples[0].documents.values()))
    before = doc.model_dump()
    build_document_html(doc, REGISTRY[0], FONT_URI, 0)
    assert doc.model_dump() == before
    assert isinstance(doc.lines[0], DocLine)


# ------------------------------------------------------------ bidirectional isolation


class Isolates(HTMLParser):
    """Records, for every word span, the bidi isolate (``bdi``) that encloses it."""

    def __init__(self):
        super().__init__()
        self.rows = []  # (word id, bdi index or None, bdi dir attribute or None)
        self._stack = []
        self._count = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "bdi":
            self._stack.append((self._count, a.get("dir")))
            self._count += 1
        if tag == "span" and a.get("class") == "w":
            index, direction = self._stack[-1] if self._stack else (None, None)
            self.rows.append((a["data-id"], index, direction))

    def handle_endtag(self, tag):
        if tag == "bdi":
            self._stack.pop()


def isolates(plan):
    parser = Isolates()
    parser.feed(plan.html)
    return {word_id: (index, direction) for word_id, index, direction in parser.rows}


LTR_FIELDS = {"invoice_number", "po_number", "delivery_number", "subtotal", "tax_total", "total"}
AUTO_FIELDS = {"vendor_name", "vendor_address", "buyer_name", "buyer_address", "currency"}
LTR_COLUMNS = {"sku", "quantity", "quantity_delivered", "unit_price", "line_total", "tax_rate"}
AUTO_COLUMNS = {"description", "unit"}


def test_identifiers_and_numbers_are_isolated_left_to_right(samples):
    for doc, _, plan in all_plans(samples):
        wrap = isolates(plan)
        for word in plan.words:
            if word.kind is None:
                continue
            if word.kind[0] == "field":
                name = word.kind[1]
                numeric_date = name.endswith("date") and doc.date_format != "textual"
                if name in LTR_FIELDS or numeric_date:
                    assert wrap[word.id][1] is not None and wrap[word.id][1] == "ltr", (
                        doc.doc_id,
                        name,
                    )
                if name in AUTO_FIELDS or (name.endswith("date") and doc.date_format == "textual"):
                    assert wrap[word.id][0] is not None and wrap[word.id][1] is None, (
                        doc.doc_id,
                        name,
                    )
            else:
                column = word.kind[2]
                if column in LTR_COLUMNS:
                    assert wrap[word.id][1] == "ltr", (doc.doc_id, column)
                if column in AUTO_COLUMNS:
                    assert wrap[word.id][0] is not None and wrap[word.id][1] is None


def test_all_words_of_one_value_share_one_isolate(samples):
    for _, _, plan in all_plans(samples):
        wrap = isolates(plan)
        for f in plan.fields.values():
            assert len({wrap[i][0] for i in f.word_ids}) == 1
        for row in plan.rows:
            for f in row.cells.values():
                assert len({wrap[i][0] for i in f.word_ids}) == 1


def test_labels_are_not_isolated(samples):
    for _, _, plan in all_plans(samples):
        wrap = isolates(plan)
        for word in plan.words:
            if word.role == "label":
                assert wrap[word.id] == (None, None)


def test_a_name_ending_in_a_full_stop_stays_in_one_isolate_inside_an_arabic_page(samples):
    doc = next(
        d
        for s in samples
        for d in s.documents.values()
        if d.label_language == "ar" and d.doc_type == "invoice"
    )
    vendor = doc.vendor.model_copy(update={"name": "Al Mostaqbal Supplies Est.", "language": "en"})
    plan = build_document_html(doc.model_copy(update={"vendor": vendor}), REGISTRY[0], FONT_URI, 0)
    name = plan.fields["vendor_name"]
    wrap = isolates(plan)
    assert [w.text for w in plan.words if w.id in name.word_ids] == [
        "Al",
        "Mostaqbal",
        "Supplies",
        "Est.",
    ]
    assert len({wrap[i] for i in name.word_ids}) == 1 and wrap[name.word_ids[0]][0] is not None


def test_buyer_name_and_address_are_on_separate_lines(samples):
    for _doc, _, plan in all_plans(samples):
        match = re.search(r'<section class="party" data-block="parties">(.*?)</section>', plan.html)
        assert match
        block = match.group(1)
        assert block.startswith("<div>") and '<div class="addr">' in block
        assert block.count("<div") == 2


# ------------------------------------------------------ thousands grouping per document

SEPARATOR = {"dot_decimal": ",", "comma_decimal": ".", "arabic_marks": "\u066c"}
GROUPABLE_FIELDS = {"subtotal", "tax_total", "total"}
GROUPABLE_COLUMNS = {"unit_price", "line_total"}


def large_amount_flags(doc, plan):
    """For every amount of 1000 or more: whether its surface carries a thousands mark."""
    separator = SEPARATOR[doc.number_format]
    found = [f for name, f in plan.fields.items() if name in GROUPABLE_FIELDS]
    found += [f for r in plan.rows for column, f in r.cells.items() if column in GROUPABLE_COLUMNS]
    return [separator in f.surface for f in found if len(f.value.split(".")[0]) >= 4]


def test_thousands_grouping_is_consistent_within_each_document(samples):
    checked = 0
    for doc, _, plan in all_plans(samples):
        flags = large_amount_flags(doc, plan)
        if len(flags) >= 2:
            checked += 1
            assert len(set(flags)) == 1, (doc.doc_id, flags)
    assert checked > 40


def test_documents_differ_in_grouping_with_the_configured_share(samples):
    firsts = [
        flags[0] for doc, _, plan in all_plans(samples) if (flags := large_amount_flags(doc, plan))
    ]
    assert len(firsts) > 40
    assert 0.5 < sum(firsts) / len(firsts) < 0.9


def test_the_plan_reports_the_documents_grouping_decision(samples):
    for doc, _, plan in all_plans(samples):
        probability = plan.style.group_thousands_probability
        assert plan.style.group_thousands is document_groups_thousands(5, doc.doc_id, probability)


def test_the_grouping_decision_depends_on_the_seed_and_both_outcomes_occur(samples):
    doc = next(
        d
        for s in samples
        for d in s.documents.values()
        if d.doc_type == "invoice" and d.total >= 1000
    )
    outcomes = set()
    for seed in range(30):
        flags = large_amount_flags(doc, build_document_html(doc, REGISTRY[0], FONT_URI, seed))
        assert len(set(flags)) == 1
        outcomes.add(flags[0])
    assert outcomes == {True, False}

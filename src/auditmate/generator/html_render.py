from __future__ import annotations

import hashlib
import html
import random
from dataclasses import dataclass, replace
from typing import Literal

from auditmate.annotation import HEADER_FIELDS
from auditmate.generator.content import DocLine, DocumentContent
from auditmate.generator.labels import LABELS
from auditmate.generator.surface import (
    SurfaceStyle,
    apply_digits,
    canonical_amount,
    canonical_quantity,
    document_groups_thousands,
    format_amount,
    format_currency,
    format_date,
    format_identifier,
    format_percent,
    format_quantity,
    word_script,
)
from auditmate.generator.templates import TemplateSpec

PAGE_WIDTH, PAGE_HEIGHT = 794, 1123  # A4 at 96 CSS dpi

COLUMN_SETS = {
    "standard": ["no", "sku", "description", "unit", "quantity", "unit_price", "line_total"],
    "price_first": ["no", "description", "sku", "unit_price", "quantity", "unit", "line_total"],
    "compact": ["description", "quantity", "unit_price", "line_total"],
}

Role = Literal["value", "label", "other"]


@dataclass(frozen=True)
class ExpectedWord:
    id: str
    text: str
    page: int
    role: Role
    script: str
    kind: tuple | None  # ("field", name) or ("cell", row, column) or None


@dataclass(frozen=True)
class FieldSurface:
    value: str
    surface: str
    word_ids: tuple[str, ...]


@dataclass(frozen=True)
class RowPlan:
    row: int
    page: int
    line_keys: tuple[str, ...]
    cells: dict[str, FieldSurface]


@dataclass(frozen=True)
class RenderPlan:
    doc_id: str
    doc_type: str
    template_id: str
    font: str
    direction: str
    label_language: str
    html: str
    words: tuple[ExpectedWord, ...]
    pages: int
    fields: dict[str, FieldSurface]
    rows: tuple[RowPlan, ...]
    style: SurfaceStyle


def surface_rng(master_seed: int, doc_id: str) -> random.Random:
    digest = hashlib.sha256(f"{master_seed}:surface:{doc_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class _Emitter:
    def __init__(self) -> None:
        self.words: list[ExpectedWord] = []
        self.page = 0

    def phrase(
        self, text: str, role: Role, kind: tuple | None = None, isolate: str | None = None
    ) -> tuple[str, list[str]]:
        """Emit the words of ``text``; ``isolate`` wraps them in a bidi isolate.

        ``"ltr"`` keeps identifiers, numbers and numeric dates in written order inside a
        right-to-left page; ``"auto"`` lets names, addresses and descriptions take the
        direction of their own first strong character, so trailing punctuation stays put.
        """
        spans, ids = [], []
        for token in text.split():
            word_id = f"w{len(self.words):04d}"
            self.words.append(
                ExpectedWord(word_id, token, self.page, role, word_script(token), kind)
            )
            spans.append(f'<span class="w" data-id="{word_id}">{html.escape(token)}</span>')
            ids.append(word_id)
        markup = " ".join(spans)
        if isolate == "ltr":
            markup = f'<bdi dir="ltr">{markup}</bdi>'
        elif isolate == "auto":
            markup = f"<bdi>{markup}</bdi>"
        return markup, ids


def _css(template: TemplateSpec, direction: str, font_uri: str) -> str:
    family = template.font
    base = f"{font_uri.rstrip('/')}/{family}/{family}"
    return f"""
@font-face {{ font-family: 'DocFont'; font-weight: 400; src: url('{base}-Regular.ttf'); }}
@font-face {{ font-family: 'DocFont'; font-weight: 700; src: url('{base}-Bold.ttf'); }}
@page {{ size: {PAGE_WIDTH}px {PAGE_HEIGHT}px; margin: 0 }}
html, body {{ margin: 0; background: #fff }}
body {{ font-family: 'DocFont', sans-serif; font-size: 15px; color: #111; direction: {direction} }}
.page {{ position: relative; width: {PAGE_WIDTH}px; height: {PAGE_HEIGHT}px; overflow: hidden;
        box-sizing: border-box; padding: 44px 48px; page-break-after: always; break-after: page }}
.title {{ font-size: 24px; font-weight: 700; margin: 0 0 10px }}
.hdr {{ margin-bottom: 16px; text-align: {{HEADER}} }}
.hdr .name {{ font-size: 18px; font-weight: 700 }}
.meta {{ margin: 8px 0 14px; border-collapse: collapse }}
.meta td {{ padding: 3px 0; padding-inline-end: 18px }}
.kv {{ display: inline-block; margin-inline-end: 22px; margin-bottom: 4px }}
.lbl {{ font-weight: 700 }}
.w {{ white-space: nowrap }}
bdi[dir="ltr"] {{ unicode-bidi: isolate-override }}
.party {{ margin: 8px 0 14px }}
table.lines {{ width: 100%; border-collapse: collapse; margin: 10px 0 }}
table.lines th, table.lines td {{ padding: 7px 8px; text-align: start }}
table.lines th {{ font-weight: 700 }}
.ruled th, .ruled td {{ border: 1px solid #444 }}
.zebra th {{ border-bottom: 2px solid #444 }}
.zebra tbody tr:nth-child(even) td {{ background: #ececec }}
.unruled th {{ border-bottom: 1px solid #444 }}
.totals {{ width: 46%; margin-top: 8px;
          margin-inline-start: {{TOTALS_START}}; margin-inline-end: {{TOTALS_END}} }}
.totals .row {{ display: flex; justify-content: space-between; padding: 4px 0;
               border-bottom: 1px solid #bbb }}
.totals .row.grand {{ font-weight: 700; border-bottom: 2px solid #444 }}
.stamp {{ margin-top: 26px; width: 210px; height: 74px; border: 2px dashed #666;
         padding: 8px; box-sizing: border-box }}
"""


def _style_of(content: DocumentContent) -> SurfaceStyle:
    return SurfaceStyle(
        digit_script=content.digit_script,
        number_format=content.number_format,
        date_format=content.date_format,
        language=content.label_language,
    )


def _columns(content: DocumentContent, template: TemplateSpec) -> list[str]:
    base = list(COLUMN_SETS[template.columns])
    if content.doc_type == "delivery_record":
        base = [c for c in base if c not in ("unit_price", "line_total")]
        shows_ordered = any(line.quantity is not None for line in content.lines)
        position = base.index("quantity")
        replacement = (["quantity"] if shows_ordered else []) + ["quantity_delivered"]
        return base[:position] + replacement + base[position + 1 :]
    if template.tax_column:
        base.insert(base.index("line_total"), "tax_rate")
    return base


def build_document_html(
    content: DocumentContent, template: TemplateSpec, font_uri: str, master_seed: int = 0
) -> RenderPlan:
    labels = LABELS[content.label_language]
    direction = "rtl" if content.label_language == "ar" else "ltr"
    base_style = _style_of(content)
    style = replace(
        base_style,
        group_thousands=document_groups_thousands(
            master_seed, content.doc_id, base_style.group_thousands_probability
        ),
    )
    rng = surface_rng(master_seed, content.doc_id)
    emit = _Emitter()
    vocabulary = HEADER_FIELDS[content.doc_type]
    fields: dict[str, FieldSurface] = {}

    def label(key: str) -> str:
        return f'<span class="lbl">{emit.phrase(labels[key], "label")[0]}</span>'

    def value(
        name: str | None,
        canonical: str,
        surface: str,
        role: Role = "value",
        isolate: str = "auto",
    ) -> str:
        annotated = name is not None and name in vocabulary
        kind = ("field", name) if annotated else None
        markup, ids = emit.phrase(surface, role if annotated else "other", kind, isolate)
        if annotated:
            fields[name] = FieldSurface(canonical, surface, tuple(ids))
        return markup

    def date_value(name: str | None, when) -> str:
        isolate = "auto" if style.date_format == "textual" else "ltr"
        return value(name, when.isoformat(), format_date(when, style, rng), isolate=isolate)

    def amount_value(name: str | None, amount) -> str:
        surface = format_amount(amount, style, rng)
        return value(name, canonical_amount(amount), surface, isolate="ltr")

    def party(entity, name_field: str | None, address_field: str | None) -> tuple[str, str]:
        name = value(name_field, entity.name, entity.name)
        address = value(address_field, entity.address, entity.address)
        return name, address

    # ---- which party and which fields the document carries -----------------------------
    doc_type = content.doc_type
    if doc_type == "purchase_order":
        issuer, issuer_fields = content.buyer, ("buyer_name", None)
        other, other_fields, other_label = content.vendor, ("vendor_name", None), "vendor"
        number_field, date_field = "po_number", "po_date"
    elif doc_type == "invoice":
        issuer, issuer_fields = content.vendor, ("vendor_name", "vendor_address")
        other, other_fields, other_label = content.buyer, ("buyer_name", "buyer_address"), "buyer"
        number_field, date_field = "invoice_number", "invoice_date"
    else:
        issuer, issuer_fields = content.vendor, ("vendor_name", None)
        other, other_fields, other_label = content.buyer, ("buyer_name", None), "buyer"
        number_field, date_field = "delivery_number", "delivery_date"

    pages: list[list[str]] = [[]]

    # ---- header ----------------------------------------------------------------------------
    title = emit.phrase(labels[f"title_{doc_type}"], "other")[0]
    name_html, address_html = party(issuer, *issuer_fields)
    pages[0].append(
        f'<section class="hdr" data-block="header"><div class="title">{title}</div>'
        f'<div class="name">{name_html}</div><div class="addr">{address_html}</div></section>'
    )

    # ---- meta pairs (label first, then value: logical reading order) ----------------------
    def id_value(name: str, canonical: str) -> str:
        surface = format_identifier(canonical, style, rng)
        return value(name, canonical, surface, isolate="ltr")

    meta: list[tuple[str, str]] = []

    def pair(key: str, make_value) -> None:
        meta.append((label(key), make_value()))

    pair(number_field, lambda: id_value(number_field, content.number))
    pair(date_field, lambda: date_value(date_field, content.date))
    if doc_type == "purchase_order" and content.requested_delivery_date:
        pair(
            "requested_delivery_date",
            lambda: date_value("requested_delivery_date", content.requested_delivery_date),
        )
    if doc_type != "purchase_order" and content.po_number:
        pair("po_number", lambda: id_value("po_number", content.po_number))
    if doc_type == "invoice" and content.due_date:
        pair("due_date", lambda: date_value("due_date", content.due_date))
    if doc_type != "delivery_record":
        pair(
            "currency",
            lambda: value(
                "currency", content.currency, format_currency(content.currency, style, rng)
            ),
        )
    if template.meta_layout == "table":
        rows_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in meta)
        pages[0].append(f'<table class="meta" data-block="meta">{rows_html}</table>')
    else:
        items = "".join(f'<span class="kv">{k} {v}</span>' for k, v in meta)
        pages[0].append(f'<section class="metalist" data-block="meta">{items}</section>')

    other_label_html = label(other_label)
    other_name, other_address = party(other, *other_fields)
    pages[0].append(
        f'<section class="party" data-block="parties"><div>{other_label_html} '
        f'<span class="name">{other_name}</span></div>'
        f'<div class="addr">{other_address}</div></section>'
    )

    # ---- table -------------------------------------------------------------------------------
    columns = _columns(content, template)
    indexed = list(enumerate(content.lines))
    chunks, start = [], 0
    for capacity in [template.rows_first] + [template.rows_next] * 50:
        if start >= len(indexed):
            break
        chunks.append(indexed[start : start + capacity])
        start += capacity
    row_plans: list[RowPlan] = []
    page_tables: list[str] = []
    for page_index, chunk in enumerate(chunks):
        emit.page = page_index
        header_cells = "".join(
            "<th>{}</th>".format(
                label(
                    "quantity_ordered" if (c == "quantity" and doc_type == "delivery_record") else c
                )
            )
            for c in columns
        )
        body = []
        for row_number, line in chunk:
            cells: dict[str, FieldSurface] = {}
            tds = [
                f"<td>{_cell(emit, cells, row_number, column, line, style, rng)}</td>"
                for column in columns
            ]
            row_plans.append(RowPlan(row_number, page_index, tuple(line.item_keys), cells))
            body.append("<tr>" + "".join(tds) + "</tr>")
        page_tables.append(
            f'<table class="lines {template.table_style}" data-block="table">'
            f"<thead><tr>{header_cells}</tr></thead><tbody>{''.join(body)}</tbody></table>"
        )
    pages[0].append(page_tables[0])
    for table in page_tables[1:]:
        pages.append([table])

    # ---- totals and stamp on the last page ------------------------------------------------
    last = len(pages) - 1
    emit.page = last
    tail: list[str] = []
    if doc_type != "delivery_record":
        parts = []
        specs = [
            ("subtotal", content.subtotal, False),
            ("tax", content.tax_total, False),
            ("total", content.total, True),
        ]
        for key, amount, grand in specs:
            field_name = {"subtotal": "subtotal", "tax": "tax_total", "total": "total"}[key]
            cls = "row grand" if grand else "row"
            parts.append(
                f'<div class="{cls}"><span>{label(key)}</span>'
                f"<span>{amount_value(field_name, amount)}</span></div>"
            )
        if template.totals == "inline":
            tail.append(
                f'<section class="totals inline" data-block="totals">{"".join(parts)}</section>'
            )
        else:
            tail.append(f'<section class="totals" data-block="totals">{"".join(parts)}</section>')
    if template.stamp:
        tail.append(f'<div class="stamp" data-block="stamp">{label("stamp")}</div>')
    pages[last].extend(tail)

    css = _css(template, direction, font_uri)
    start_value, end_value = {
        "end": ("auto", "0"),
        "start": ("0", "auto"),
        "inline": ("0", "0"),
    }[template.totals]
    align = {"start": "start", "end": "end", "center": "center"}[template.header]
    css = (
        css.replace("{HEADER}", align)
        .replace("{TOTALS_START}", start_value)
        .replace("{TOTALS_END}", end_value)
    )
    page_markup = "".join(
        f'<div class="page" data-page="{i}">{"".join(parts)}</div>' for i, parts in enumerate(pages)
    )
    document = (
        f'<!doctype html><html lang="{content.label_language}" dir="{direction}">'
        '<head><meta charset="utf-8">'
        f"<title>{html.escape(content.doc_id)}</title><style>{css}</style></head>"
        f"<body>{page_markup}</body></html>"
    )
    return RenderPlan(
        doc_id=content.doc_id,
        doc_type=doc_type,
        template_id=template.template_id,
        font=template.font,
        direction=direction,
        label_language=content.label_language,
        html=document,
        words=tuple(emit.words),
        pages=len(pages),
        fields=fields,
        rows=tuple(row_plans),
        style=style,
    )


def _cell(emit, cells, row_number, column, line: DocLine, style, rng) -> str:
    isolate = "auto" if column in ("description", "unit") else "ltr"

    def cell_value(canonical: str, surface: str) -> str:
        markup, ids = emit.phrase(surface, "value", ("cell", row_number, column), isolate)
        cells[column] = FieldSurface(canonical, surface, tuple(ids))
        return markup

    if column == "no":
        return emit.phrase(apply_digits(str(row_number + 1), style, rng), "other", None, "ltr")[0]
    if column == "sku":
        if line.sku is None:
            return ""
        return cell_value(line.sku, format_identifier(line.sku, style, rng))
    if column == "description":
        return cell_value(line.description, line.description)
    if column == "unit":
        return cell_value(line.unit, line.unit)
    if column in ("quantity", "quantity_delivered"):
        quantity = line.quantity if column == "quantity" else line.quantity_delivered
        if quantity is None:
            return ""
        return cell_value(canonical_quantity(quantity), format_quantity(quantity, style, rng))
    if column == "unit_price":
        return cell_value(
            canonical_amount(line.unit_price), format_amount(line.unit_price, style, rng)
        )
    if column == "line_total":
        return cell_value(
            canonical_amount(line.line_total), format_amount(line.line_total, style, rng)
        )
    if column == "tax_rate":
        return cell_value(
            canonical_quantity(line.tax_rate), format_percent(line.tax_rate, style, rng)
        )
    raise ValueError(f"unknown column {column!r}")

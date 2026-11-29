from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from auditmate.text_norm import DateFormat, NumberFormat

DocType = Literal["invoice", "purchase_order", "delivery_record", "receipt"]
ValueKind = Literal["identifier", "text", "date", "amount", "quantity", "rate", "currency"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _require_ordered_bbox(bbox: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = bbox
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"bbox must satisfy x0<x1 and y0<y1, got {bbox}")


# ------------------------------------------------------------------ vocabularies

HEADER_FIELDS: dict[str, frozenset[str]] = {
    "invoice": frozenset(
        {
            "invoice_number",
            "invoice_date",
            "due_date",
            "po_number",
            "vendor_name",
            "vendor_address",
            "buyer_name",
            "buyer_address",
            "currency",
            "subtotal",
            "tax_total",
            "total",
        }
    ),
    "purchase_order": frozenset(
        {
            "po_number",
            "po_date",
            "vendor_name",
            "buyer_name",
            "currency",
            "total",
            "requested_delivery_date",
        }
    ),
    "delivery_record": frozenset(
        {
            "delivery_number",
            "delivery_date",
            "po_number",
            "invoice_number",
            "vendor_name",
            "buyer_name",
        }
    ),
    # Receipts exist only through real-data adapters whose annotations are regions
    # without text, so there are no text-valued header fields.
    "receipt": frozenset(),
}

# Region labels of the real-data `receipt` type, exactly as spelled by the source
# (CORU/Receipt labels.txt; category ids 0..4 in this order).
RECEIPT_REGION_LABELS: tuple[str, ...] = ("Merchant", "date", "total", "no", "item")

_PRICED_COLUMNS = frozenset(
    {"description", "quantity", "unit", "unit_price", "line_total", "sku", "tax_rate"}
)
LINE_COLUMNS: dict[str, frozenset[str]] = {
    "invoice": _PRICED_COLUMNS,
    "purchase_order": _PRICED_COLUMNS,
    # Delivery records carry no prices. `quantity` is the ordered quantity (optional);
    # `quantity_delivered` is the quantity delivered in this shipment only. A transaction
    # may have several delivery records, and a partial delivery is not by itself a
    # discrepancy (see the reconciliation benchmark specification).
    "delivery_record": frozenset({"description", "quantity", "quantity_delivered", "unit", "sku"}),
    "receipt": frozenset(),
}

FIELD_KINDS: dict[str, ValueKind] = {
    "invoice_number": "identifier",
    "po_number": "identifier",
    "delivery_number": "identifier",
    "invoice_date": "date",
    "due_date": "date",
    "po_date": "date",
    "delivery_date": "date",
    "requested_delivery_date": "date",
    "vendor_name": "text",
    "vendor_address": "text",
    "buyer_name": "text",
    "buyer_address": "text",
    "currency": "currency",
    "subtotal": "amount",
    "tax_total": "amount",
    "total": "amount",
}

COLUMN_KINDS: dict[str, ValueKind] = {
    "description": "text",
    "unit": "text",
    "sku": "identifier",
    "quantity": "quantity",
    "quantity_delivered": "quantity",
    "unit_price": "amount",
    "line_total": "amount",
    "tax_rate": "rate",  # canonical value is the percentage figure: "14" means 14%
}

# ------------------------------------------------------------------------ models


class Meta(_Strict):
    language_config: Literal["ar", "en", "bilingual-labels", "mixed-content"] | None = None
    template_id: str | None = None
    font_id: str | None = None
    digit_script: Literal["western", "arabic-indic", "mixed"] | None = None
    # Declared by the generator. None means unknown (real data): ambiguous amounts and
    # dates are then reported as warnings and never silently resolved.
    number_format: NumberFormat | None = None
    date_format: DateFormat | None = None
    render_mode: Literal["digital", "scan"] | None = None
    degradation_level: Literal["clean", "mild", "moderate", "severe"] | None = None
    seed: int | None = None


class LabelCoverage(_Strict):
    words: Literal["ground_truth", "ocr_derived", "absent"]
    annotated_fields: list[str] = Field(default_factory=list)
    line_items: Literal["annotated", "partial", "unknown"]
    # Region labels (detection-style data). With "partial", a missing region is unknown,
    # never a confirmed absence: recall is measurable, precision is not.
    regions: Literal["annotated", "partial", "absent"] = "absent"


class Page(_Strict):
    page: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image: str | None = None


class Word(_Strict):
    id: str = Field(min_length=1)
    page: int = Field(ge=0)
    text: str = Field(min_length=1)
    bbox: tuple[int, int, int, int]
    script: Literal["ar", "latin", "digits", "mixed"]
    block_id: str | None = None
    line_id: str | None = None
    reading_order: int = Field(ge=0)
    role: Literal["value", "label", "other"]

    @model_validator(mode="after")
    def _bbox_is_ordered(self) -> Word:
        _require_ordered_bbox(self.bbox)
        return self


class Region(_Strict):
    """A labelled region without text (detection-style annotation).

    ``label`` is the source's class name, kept exactly as spelled by the source.
    """

    id: str = Field(min_length=1)
    page: int = Field(ge=0)
    bbox: tuple[int, int, int, int]
    label: str = Field(min_length=1)

    @model_validator(mode="after")
    def _bbox_is_ordered(self) -> Region:
        _require_ordered_bbox(self.bbox)
        return self


class FieldValue(_Strict):
    value: str = Field(min_length=1)
    surface: str = Field(min_length=1)
    word_ids: list[str] = Field(default_factory=list)


class LineItemRow(_Strict):
    row: int = Field(ge=0)
    page: int = Field(ge=0)
    # Ground truth only; empty for real-data annotations.
    line_keys: list[str] = Field(default_factory=list)
    cells: dict[str, FieldValue]


class Annotation(_Strict):
    format_version: Literal["0.2"]
    doc_id: str = Field(min_length=1)
    doc_type: DocType
    transaction_id: str | None = None
    meta: Meta = Field(default_factory=Meta)
    label_coverage: LabelCoverage
    pages: list[Page]
    words: list[Word] = Field(default_factory=list)
    regions: list[Region] = Field(default_factory=list)
    fields: dict[str, FieldValue] = Field(default_factory=dict)
    line_items: list[LineItemRow] = Field(default_factory=list)

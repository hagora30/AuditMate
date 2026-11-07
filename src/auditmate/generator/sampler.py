from __future__ import annotations

import datetime as dt
import hashlib
import random
from dataclasses import dataclass, replace
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from auditmate.generator.content import (
    CENT,
    DocLine,
    DocumentContent,
    Language,
    Party,
    compute_totals,
    line_total,
    money,
)
from auditmate.generator.pools import Entity, Pools, Unit, compose_buyer, compose_vendor
from auditmate.text_norm import DateFormat, NumberFormat
from auditmate.transaction import (
    DocumentRef,
    ItemTruth,
    LegitimateDifference,
    Transaction,
    Vendor,
    transaction_class,
)
from auditmate.transaction_validator import validate_transaction
from tests.test_surface import rng

LANGUAGE_CONFIGS = ("ar", "en", "mixed-content")
MECHANISMS = (
    "partial_delivery",
    "multi_shipment",
    "partial_invoicing",
    "split_line",
    "description_variant",
    "vendor_script_variant",
)
MAX_LONG_LINES = 40
_QUANTITY_CHOICES = (1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50)
_MAX_QUANTITY = {"month": 12, "year": 3, "day": 10, "trip": 10, "visit": 12, "service": 5}
_DECIMAL_MAX_QUANTITY = {"ton": 30, "m3": 40}
_PO_PREFIXES = ("PO", "PUR", "ORD")
_INVOICE_PREFIXES = ("INV", "SI", "TX")
_DELIVERY_PREFIXES = ("DN", "DLV", "GRN")


class SamplerConfig(BaseModel):
    """All tunable sampler settings. Weights need not sum to one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    master_seed: int = 0
    currency_weights: dict[str, float] = Field(
        default_factory=lambda: {"EGP": 0.80, "USD": 0.05, "EUR": 0.05, "SAR": 0.05, "AED": 0.05}
    )
    fx_per_egp: dict[str, Decimal] = Field(
        default_factory=lambda: {
            "EGP": Decimal("1"),
            "USD": Decimal("0.02"),
            "EUR": Decimal("0.018"),
            "SAR": Decimal("0.075"),
            "AED": Decimal("0.073"),
        }
    )
    tax_rate: Decimal = Field(default=Decimal("14"), ge=0, le=100)
    language_weights: dict[str, float] = Field(
        default_factory=lambda: {"ar": 0.4, "en": 0.2, "mixed-content": 0.4}
    )
    legitimate_share: float = Field(default=0.5, ge=0, le=1)
    line_count_weights: dict[int, float] = Field(
        default_factory=lambda: {
            1: 0.10,
            2: 0.20,
            3: 0.25,
            4: 0.20,
            5: 0.12,
            6: 0.07,
            7: 0.04,
            8: 0.02,
        }
    )
    # Long documents: with this probability a transaction gets a long item list (from
    # ``long_line_count_weights``) and a vendor of a general sector, whose catalogue is big
    # enough. Zero keeps the sampler's random stream, and so every output, unchanged.
    long_document_probability: float = Field(default=0.0, ge=0, le=1)
    long_line_count_weights: dict[int, float] = Field(
        default_factory=lambda: {11: 0.20, 12: 0.20, 14: 0.20, 16: 0.15, 18: 0.15, 20: 0.10}
    )

    max_shipments: int = Field(default=3, ge=2, le=5)
    sku_omission_probability: float = Field(default=0.1, ge=0, le=1)
    ie_item_probability: float = Field(default=0.3, ge=0, le=1)
    delivery_shows_ordered_probability: float = Field(default=0.5, ge=0, le=1)
    grocery_price_egp: tuple[Decimal, Decimal] = (Decimal("5"), Decimal("150"))
    po_date_start: dt.date = dt.date(2026, 1, 1)
    po_date_end: dt.date = dt.date(2026, 9, 30)
    arabic_digit_script_weights: dict[str, float] = Field(
        default_factory=lambda: {"arabic-indic": 0.6, "western": 0.3, "mixed": 0.1}
    )
    date_format_weights: dict[str, float] = Field(
        default_factory=lambda: {"dmy": 0.6, "ymd": 0.25, "textual": 0.15}
    )
    arabic_marks_probability: float = Field(default=0.75, ge=0, le=1)
    comma_decimal_probability: float = Field(default=0.05, ge=0, le=1)

    @staticmethod
    def _check_weights(name: str, weights: dict, allowed: set | None = None) -> None:
        if not weights or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError(f"{name}: weights must be non-negative with a positive sum")
        if allowed is not None and not set(weights) <= allowed:
            raise ValueError(f"{name}: unknown keys {sorted(set(weights) - allowed)}")

    @field_validator("language_weights")
    @classmethod
    def _languages(cls, value: dict[str, float]) -> dict[str, float]:
        cls._check_weights("language_weights", value, set(LANGUAGE_CONFIGS))
        return value

    @field_validator("arabic_digit_script_weights")
    @classmethod
    def _digits(cls, value: dict[str, float]) -> dict[str, float]:
        cls._check_weights(
            "arabic_digit_script_weights", value, {"arabic-indic", "western", "mixed"}
        )
        return value

    @field_validator("date_format_weights")
    @classmethod
    def _dates(cls, value: dict[str, float]) -> dict[str, float]:
        cls._check_weights("date_format_weights", value, {"dmy", "ymd", "textual"})
        return value

    @field_validator("line_count_weights")
    @classmethod
    def _lines(cls, value: dict[int, float]) -> dict[int, float]:
        cls._check_weights("line_count_weights", value)
        if min(value) < 1:
            raise ValueError("line_count_weights: counts must be at least 1")
        return value

    @model_validator(mode="after")
    def _currencies(self) -> SamplerConfig:
        self._check_weights("currency_weights", self.currency_weights)
        if "EGP" not in self.fx_per_egp or self.fx_per_egp["EGP"] != 1:
            raise ValueError("fx_per_egp must contain EGP with factor 1")
        if not set(self.currency_weights) <= set(self.fx_per_egp):
            raise ValueError("every weighted currency needs an fx_per_egp entry")
        if any(f <= 0 for f in self.fx_per_egp.values()):
            raise ValueError("fx_per_egp factors must be positive")
        if self.po_date_end <= self.po_date_start:
            raise ValueError("po_date_end must be after po_date_start")
        return self

    @field_validator("long_line_count_weights")
    @classmethod
    def _long_lines(cls, value: dict[int, float]) -> dict[int, float]:
        cls._check_weights("long_line_count_weights", value)
        if min(value) < 1 or max(value) > MAX_LONG_LINES:
            raise ValueError(f"long_line_count_weights: counts must be 1..{MAX_LONG_LINES}")
        return value


@dataclass(frozen=True)
class SampledTransaction:
    index: int
    split: str
    tax_rate: Decimal
    transaction: Transaction
    documents: dict[str, DocumentContent]

    @property
    def scenario(self) -> str:
        return transaction_class(self.transaction)


@dataclass
class _Item:
    key: str
    sku: str
    unit: Unit
    price: Decimal
    ar: str | None
    en: str | None
    text: str | None
    model: str
    ordered: Decimal
    step: Decimal
    delivered: list[Decimal]
    invoiced: Decimal
    split_invoice: bool = False

    def description(self, language: Language) -> tuple[str, Language | None]:
        if self.text is not None:
            return self.text, None
        base = self.ar if language == "ar" else self.en
        return f"{base} {self.model}".strip(), language

    @property
    def has_both_languages(self) -> bool:
        return self.text is None


def derive_rng(master_seed: int, split: str, index: int) -> random.Random:
    digest = hashlib.sha256(f"{master_seed}:{split}:{index}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _pick(rng: random.Random, weights: dict):
    keys = sorted(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def _units(quantity: Decimal, step: Decimal) -> int:
    return int(quantity / step)


def _split(rng: random.Random, total: Decimal, parts: int, step: Decimal) -> list[Decimal]:
    units = _units(total, step)
    cuts = sorted(rng.sample(range(1, units), parts - 1))
    bounds = [0, *cuts, units]
    return [step * (b - a) for a, b in zip(bounds, bounds[1:], strict=False)]


def _scale_down(rng: random.Random, total: Decimal, step: Decimal) -> Decimal:
    units = _units(total, step)
    return step * max(1, min(units - 1, int(units * rng.uniform(0.4, 0.9))))


def _draw_quantity(rng: random.Random, unit: Unit) -> tuple[Decimal, Decimal]:
    if unit.integer:
        limit = _MAX_QUANTITY.get(unit.key, 50)
        return Decimal(rng.choice([q for q in _QUANTITY_CHOICES if q <= limit])), Decimal(1)
    limit = _DECIMAL_MAX_QUANTITY.get(unit.key, 40)
    return Decimal(rng.randint(5, limit * 10)) / 10, Decimal("0.1")


def _to_currency(price_egp: Decimal, currency: str, config: SamplerConfig) -> Decimal:
    return max(money(price_egp * config.fx_per_egp[currency]), CENT)


def _draw_price_egp(rng: random.Random, low: Decimal, high: Decimal) -> Decimal:
    return Decimal(rng.randint(int(low * 2), int(high * 2))) / 2


def _choose_items(
    rng, pools: Pools, vendor: Entity, config: SamplerConfig, currency: str, line_weights: dict
):
    sector = next(s for s in pools.sectors if s.key == vendor.sector)
    general = "all" in sector.categories
    candidates = [p for p in pools.products if general or p.category in sector.categories]
    groceries = list(pools.grocery) if general else []
    count = _pick(rng, line_weights)
    items: list[_Item] = []
    for number in range(1, count + 1):
        key = f"item_{number:02d}"
        use_grocery = bool(groceries) and (
            not candidates or rng.random() < config.ie_item_probability
        )
        if use_grocery:
            grocery = groceries.pop(rng.randrange(len(groceries)))
            unit = pools.units["piece"]
            low, high = config.grocery_price_egp
            item = _Item(
                key,
                grocery.id,
                unit,
                Decimal(0),
                None,
                None,
                grocery.text,
                "",
                Decimal(0),
                Decimal(1),
                [],
                Decimal(0),
            )
        elif candidates:
            product = candidates.pop(rng.randrange(len(candidates)))
            unit = pools.units[product.unit]
            model = rng.choice(product.models) if product.models else ""
            sku = product.id + (f"-{product.models.index(model) + 1}" if product.models else "")
            low, high = product.price_egp
            item = _Item(
                key,
                sku,
                unit,
                Decimal(0),
                product.ar,
                product.en,
                None,
                model,
                Decimal(0),
                Decimal(1),
                [],
                Decimal(0),
            )
        else:
            break
        item.price = _to_currency(_draw_price_egp(rng, low, high), currency, config)
        item.ordered, item.step = _draw_quantity(rng, item.unit)
        item.delivered = [item.ordered]
        item.invoiced = item.ordered
        items.append(item)
    return items


def _formats(rng: random.Random, config: SamplerConfig, label_language: Language):
    if label_language == "ar":
        digits = _pick(rng, config.arabic_digit_script_weights)
    else:
        digits = "western"
    if digits == "arabic-indic":
        number: NumberFormat = (
            "arabic_marks" if rng.random() < config.arabic_marks_probability else "dot_decimal"
        )
    elif digits == "mixed":
        number = "dot_decimal" if rng.random() < 0.7 else "arabic_marks"
    else:
        number = (
            "comma_decimal" if rng.random() < config.comma_decimal_probability else "dot_decimal"
        )
    date_format: DateFormat = _pick(rng, config.date_format_weights)
    return digits, number, date_format


def _proper_subset(rng: random.Random, population: list[str]) -> list[str]:
    size = rng.randint(1, len(population) - 1)
    chosen = set(rng.sample(population, size))
    return [p for p in population if p in chosen]


def sample_transaction(
    index: int, config: SamplerConfig, pools: Pools, *, validate: bool = True
) -> SampledTransaction:
    rng = derive_rng(config.master_seed, pools.split, index)
    tag = f"{pools.split[0]}{index:06d}"
    transaction_id, po_id, inv_id = f"txn_{tag}", f"po_{tag}", f"inv_{tag}"

    currency = _pick(rng, config.currency_weights)
    base = _pick(rng, config.language_weights)
    if base == "mixed-content":
        label_language, entity_language = rng.choice([("ar", "en"), ("en", "ar")])
    else:
        label_language = entity_language = base
    other = "en" if entity_language == "ar" else "ar"

    long_document = (
        config.long_document_probability > 0 and rng.random() < config.long_document_probability
    )
    general = tuple(s for s in pools.sectors if "all" in s.categories)
    vendor_pools = replace(pools, sectors=general) if long_document and general else pools
    vendor, buyer = compose_vendor(rng, vendor_pools), compose_buyer(rng, pools)
    line_weights = config.long_line_count_weights if long_document else config.line_count_weights
    items = _choose_items(rng, pools, vendor, config, currency, line_weights)

    # ---- scenario: clean or legitimate differences only -------------------------------
    legitimate = rng.random() < config.legitimate_share
    selected = [m for m in MECHANISMS if rng.random() < 0.45] if legitimate else []
    if legitimate and not selected:
        selected = [rng.choice(MECHANISMS)]
    applied: dict[str, list[str]] = {}

    def eligible(predicate) -> list[_Item]:
        return [i for i in items if predicate(i)]

    def choose(candidates: list[_Item]) -> list[_Item]:
        """A random non-empty subset of the candidates (empty only if there are none)."""
        if not candidates:
            return []
        chosen = [i for i in candidates if rng.random() < 0.5]
        return chosen or [rng.choice(candidates)]

    if "partial_delivery" in selected:
        picked = choose(eligible(lambda i: _units(i.ordered, i.step) >= 2))
        for item in picked:
            item.delivered = [_scale_down(rng, item.ordered, item.step)]
            item.invoiced = item.delivered[0]
        if picked:
            applied["partial_delivery"] = [i.key for i in picked]
    shipments = 1
    if "multi_shipment" in selected:
        shipments = rng.randint(2, config.max_shipments)
        picked = choose(eligible(lambda i: _units(i.delivered[0], i.step) >= shipments))
        for item in picked:
            item.delivered = _split(rng, item.delivered[0], shipments, item.step)
            item.invoiced = sum(item.delivered, Decimal(0))
        if picked:
            applied["multi_shipment"] = [i.key for i in picked]
        else:
            shipments = 1
    for item in items:
        item.delivered = item.delivered + [Decimal(0)] * (shipments - len(item.delivered))
    if "partial_invoicing" in selected:
        picked = choose(eligible(lambda i: _units(sum(i.delivered, Decimal(0)), i.step) >= 2))
        for item in picked:
            item.invoiced = _scale_down(rng, sum(item.delivered, Decimal(0)), item.step)
        if picked:
            applied["partial_invoicing"] = [i.key for i in picked]
    if "split_line" in selected:
        picked = choose(eligible(lambda i: _units(i.invoiced, i.step) >= 2))
        for item in picked:
            item.split_invoice = True
        if picked:
            applied["split_line"] = [i.key for i in picked]

    dlv_ids = [f"dlv_{tag}{chr(97 + k)}" for k in range(shipments)]
    doc_ids = [po_id, *dlv_ids, inv_id]

    def docs_with(item: _Item) -> list[str]:
        return [po_id, *[d for k, d in enumerate(dlv_ids) if item.delivered[k] > 0], inv_id]

    vendor_language = {d: entity_language for d in doc_ids}
    description_language = {(d, i.key): entity_language for d in doc_ids for i in items}
    description_docs: dict[str, list[str]] = {}
    if "description_variant" in selected:
        picked = choose(eligible(lambda i: i.has_both_languages))
        for item in picked:
            flipped = _proper_subset(rng, docs_with(item))
            description_docs[item.key] = flipped
            for d in flipped:
                description_language[(d, item.key)] = other
        if picked:
            applied["description_variant"] = [i.key for i in picked]
    vendor_docs: list[str] = []
    if "vendor_script_variant" in selected or (legitimate and not applied):
        vendor_docs = _proper_subset(rng, doc_ids)
        for d in vendor_docs:
            vendor_language[d] = other
        applied["vendor_script_variant"] = []

    # ---- dates and identifiers ----------------------------------------------------------
    span = (config.po_date_end - config.po_date_start).days
    po_date = config.po_date_start + dt.timedelta(days=rng.randint(0, span))
    requested = po_date + dt.timedelta(days=rng.randint(7, 30))
    window = (requested - po_date).days + 5
    delivery_dates = sorted(
        po_date + dt.timedelta(days=d) for d in rng.sample(range(1, window + 1), shipments)
    )
    invoice_date = delivery_dates[-1] + dt.timedelta(days=rng.randint(0, 5))
    due_date = (
        invoice_date + dt.timedelta(days=rng.choice([15, 30, 45, 60]))
        if rng.random() < 0.7
        else None
    )
    serial, year = index + 1, po_date.year
    po_number = f"{rng.choice(_PO_PREFIXES)}-{year}-{serial:05d}"
    invoice_number = f"{rng.choice(_INVOICE_PREFIXES)}-{year}-{serial:05d}"
    delivery_prefix = rng.choice(_DELIVERY_PREFIXES)
    delivery_numbers = [f"{delivery_prefix}-{year}-{serial:05d}-{k + 1}" for k in range(shipments)]

    # ---- document contents --------------------------------------------------------------
    def party(entity: Entity, language: Language) -> Party:
        if language == "ar":
            return Party(name=entity.ar, address=entity.address_ar, language="ar")
        return Party(name=entity.en, address=entity.address_en, language="en")

    def row(item: _Item, doc_id: str, **amounts) -> DocLine:
        text, lang = item.description(description_language[(doc_id, item.key)])
        omit = rng.random() < config.sku_omission_probability
        unit = item.unit.ar if (lang or entity_language) == "ar" else item.unit.en
        return DocLine(
            item_keys=[item.key],
            description=text,
            description_language=lang,
            sku=None if omit else item.sku,
            unit=unit,
            **amounts,
        )

    def priced(item: _Item, doc_id: str, quantity: Decimal) -> DocLine:
        return row(
            item,
            doc_id,
            quantity=quantity,
            unit_price=item.price,
            line_total=line_total(quantity, item.price),
            tax_rate=config.tax_rate,
        )

    def header(
        doc_id: str, doc_type: str, number: str, date: dt.date, lines: list[DocLine], **extra
    ):
        digits, number_format, date_format = _formats(rng, config, label_language)
        totals = {}
        if doc_type != "delivery_record":
            subtotal, tax_total, total = compute_totals(
                (ln.line_total for ln in lines), config.tax_rate
            )
            totals = {"subtotal": subtotal, "tax_total": tax_total, "total": total}
        return DocumentContent(
            doc_id=doc_id,
            doc_type=doc_type,
            transaction_id=transaction_id,
            label_language=label_language,
            digit_script=digits,
            number_format=number_format,
            date_format=date_format,
            currency=currency,
            vendor=party(vendor, vendor_language[doc_id]),
            buyer=party(buyer, entity_language),
            number=number,
            date=date,
            lines=lines,
            **totals,
            **extra,
        )

    documents: dict[str, DocumentContent] = {}
    documents[po_id] = header(
        po_id,
        "purchase_order",
        po_number,
        po_date,
        [priced(i, po_id, i.ordered) for i in items],
        requested_delivery_date=requested,
    )
    for k, dlv_id in enumerate(dlv_ids):
        show_ordered = rng.random() < config.delivery_shows_ordered_probability
        lines = [
            row(
                i,
                dlv_id,
                quantity=i.ordered if show_ordered else None,
                quantity_delivered=i.delivered[k],
            )
            for i in items
            if i.delivered[k] > 0
        ]
        documents[dlv_id] = header(
            dlv_id,
            "delivery_record",
            delivery_numbers[k],
            delivery_dates[k],
            lines,
            po_number=po_number,
        )
    invoice_lines: list[DocLine] = []
    for item in items:
        quantities = (
            _split(rng, item.invoiced, 2, item.step) if item.split_invoice else [item.invoiced]
        )
        invoice_lines.extend(priced(item, inv_id, q) for q in quantities)
    documents[inv_id] = header(
        inv_id,
        "invoice",
        invoice_number,
        invoice_date,
        invoice_lines,
        po_number=po_number,
        due_date=due_date,
    )

    # ---- ground truth -------------------------------------------------------------------
    def canonical(item: _Item) -> str:
        return item.text if item.text is not None else f"{item.en} {item.model}".strip()

    truth_items = {
        i.key: ItemTruth(
            description=canonical(i),
            sku=i.sku,
            unit=i.unit.en,
            origin="ordered",
            unit_price=i.price,
            ordered_quantity=i.ordered,
            delivered={d: i.delivered[k] for k, d in enumerate(dlv_ids) if i.delivered[k] > 0},
            invoiced={inv_id: i.invoiced},
        )
        for i in items
    }
    legitimate_records: list[LegitimateDifference] = []
    for mechanism in MECHANISMS:
        for key in applied.get(mechanism, []):
            item = next(i for i in items if i.key == key)
            with_item = [d for k, d in enumerate(dlv_ids) if item.delivered[k] > 0]
            documents_for = {
                "partial_delivery": [po_id, *with_item],
                "multi_shipment": with_item,
                "partial_invoicing": [*with_item, inv_id],
                "split_line": [inv_id],
                "description_variant": description_docs.get(key, []),
            }[mechanism]
            legitimate_records.append(
                LegitimateDifference(type=mechanism, documents=documents_for, item_key=key)
            )
    if "vendor_script_variant" in applied:
        legitimate_records.append(
            LegitimateDifference(type="vendor_script_variant", documents=vendor_docs)
        )

    canonical_name, alias = (
        (vendor.ar, vendor.en) if entity_language == "ar" else (vendor.en, vendor.ar)
    )
    transaction = Transaction(
        transaction_id=transaction_id,
        benchmark_version="0.1",
        seed=config.master_seed,
        documents=[
            DocumentRef(doc_id=po_id, doc_type="purchase_order"),
            *[DocumentRef(doc_id=d, doc_type="delivery_record") for d in dlv_ids],
            DocumentRef(doc_id=inv_id, doc_type="invoice"),
        ],
        vendor=Vendor(name=canonical_name, aliases=[alias]),
        currency=currency,
        items=truth_items,
        clean=not legitimate_records,
        discrepancies=[],
        legitimate_differences=legitimate_records,
    )
    if validate:
        errors = [i for i in validate_transaction(transaction) if i.severity == "error"]
        if errors:
            raise ValueError(f"sampler produced an invalid transaction: {errors}")
    return SampledTransaction(index, pools.split, config.tax_rate, transaction, documents)

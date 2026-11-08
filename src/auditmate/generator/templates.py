from __future__ import annotations

import random
from dataclasses import dataclass, fields
from typing import Literal

MIN_LAYOUT_DISTANCE = 2
FONT_FILES = {
    "NotoNaskhArabic": "NotoNaskhArabic",
    "NotoSansArabic": "NotoSansArabic",
    "Amiri": "Amiri",
    "Cairo": "Cairo",
}
HELD_OUT_FONTS = frozenset({"Cairo"})


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    split: Literal["dev", "heldout"]
    font: str
    header: Literal["start", "end", "center"]
    table_style: Literal["ruled", "zebra", "unruled"]
    totals: Literal["start", "end", "inline"]
    columns: Literal["standard", "price_first", "compact"]
    tax_column: bool
    stamp: bool
    meta_layout: Literal["table", "list"]
    rows_first: int
    rows_next: int = 20


_LAYOUT_AXES = tuple(
    f.name
    for f in fields(TemplateSpec)
    if f.name not in {"template_id", "split", "font", "rows_first", "rows_next"}
)

REGISTRY: tuple[TemplateSpec, ...] = (
    TemplateSpec(
        "T1",
        "dev",
        "NotoNaskhArabic",
        "start",
        "ruled",
        "end",
        "standard",
        False,
        False,
        "table",
        10,
    ),
    TemplateSpec(
        "T2", "dev", "NotoSansArabic", "end", "zebra", "start", "price_first", True, True, "list", 8
    ),
    TemplateSpec(
        "T3", "dev", "Amiri", "center", "unruled", "inline", "compact", False, False, "table", 10
    ),
    TemplateSpec(
        "T4",
        "dev",
        "NotoNaskhArabic",
        "start",
        "zebra",
        "end",
        "price_first",
        True,
        False,
        "list",
        10,
    ),
    TemplateSpec(
        "T5", "heldout", "Cairo", "end", "unruled", "start", "standard", True, True, "table", 8
    ),
    TemplateSpec(
        "T6",
        "heldout",
        "NotoSansArabic",
        "center",
        "ruled",
        "inline",
        "price_first",
        False,
        False,
        "list",
        10,
    ),
    TemplateSpec(
        "T7", "dev", "Amiri", "center", "zebra", "end", "standard", True, True, "table", 8
    ),
    TemplateSpec(
        "T8",
        "heldout",
        "NotoSansArabic",
        "start",
        "unruled",
        "inline",
        "standard",
        False,
        True,
        "list",
        8,
    ),
)


def layout_distance(a: TemplateSpec, b: TemplateSpec) -> int:
    """Number of layout axes on which two templates differ."""
    return sum(getattr(a, axis) != getattr(b, axis) for axis in _LAYOUT_AXES)


def templates_for(split: str) -> tuple[TemplateSpec, ...]:
    if split not in ("dev", "heldout"):
        raise ValueError(f"unknown split {split!r}")
    return tuple(t for t in REGISTRY if t.split == split)


def get_template(template_id: str) -> TemplateSpec:
    return next(t for t in REGISTRY if t.template_id == template_id)


def assign_templates(rng: random.Random, split: str) -> tuple[TemplateSpec, TemplateSpec]:
    """Return (buyer template for the purchase order, vendor template for delivery and invoice)."""
    pool = templates_for(split)
    return rng.choice(pool), rng.choice(pool)

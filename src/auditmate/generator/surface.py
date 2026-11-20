from __future__ import annotations

import datetime as dt
import hashlib
import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from auditmate.text_norm import (
    ARABIC_DECIMAL_SEPARATOR,
    ARABIC_INDIC_DIGITS,
    ARABIC_THOUSANDS_SEPARATOR,
    DateFormat,
    NumberFormat,
)

DigitScript = Literal["western", "arabic-indic", "mixed"]
Language = Literal["ar", "en"]

_TO_ARABIC = str.maketrans("0123456789", ARABIC_INDIC_DIGITS)
MONTHS_AR = ("يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر").split()
MONTHS_EN = (
    "January February March April May June July August September October November December"
).split()
CURRENCY_AR = {
    "EGP": ("جنيه مصري", "ج.م"),
    "USD": ("دولار",),
    "EUR": ("يورو",),
    "SAR": ("ر.س", "ريال"),
    "AED": ("د.إ", "درهم"),
}
CURRENCY_EN = {
    "EGP": ("EGP", "E£"),
    "USD": ("USD", "$", "US$"),
    "EUR": ("EUR", "€"),
    "SAR": ("SAR",),
    "AED": ("AED",),
}


@dataclass(frozen=True)
class SurfaceStyle:
    digit_script: DigitScript
    number_format: NumberFormat
    date_format: DateFormat
    language: Language
    group_thousands_probability: float = 0.7
    group_thousands: bool | None = None


def to_arabic_digits(text: str) -> str:
    return text.translate(_TO_ARABIC)


def _use_arabic_digits(style: SurfaceStyle, rng: random.Random) -> bool:
    if style.digit_script == "arabic-indic":
        return True
    return style.digit_script == "mixed" and rng.random() < 0.5


def apply_digits(text: str, style: SurfaceStyle, rng: random.Random) -> str:
    """Convert the digits of one value according to the digit script."""
    return to_arabic_digits(text) if _use_arabic_digits(style, rng) else text


def _separators(number_format: NumberFormat) -> tuple[str, str]:
    """Return (decimal separator, thousands separator)."""
    if number_format == "dot_decimal":
        return ".", ","
    if number_format == "comma_decimal":
        return ",", "."
    return ARABIC_DECIMAL_SEPARATOR, ARABIC_THOUSANDS_SEPARATOR


def _group(integer_part: str, separator: str) -> str:
    groups = []
    while len(integer_part) > 3:
        groups.append(integer_part[-3:])
        integer_part = integer_part[:-3]
    return separator.join([integer_part, *reversed(groups)])


def _group_this_number(style: SurfaceStyle, rng: random.Random) -> bool:
    if style.group_thousands is not None:
        return style.group_thousands
    return rng.random() < style.group_thousands_probability


def document_groups_thousands(master_seed: int, doc_id: str, probability: float) -> bool:
    """One grouping decision per document. It comes from a hash, not from the surface random
    stream, so the document's other random choices do not depend on it."""
    digest = hashlib.sha256(f"{master_seed}:grouping:{doc_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < probability


def format_number(
    value: Decimal, style: SurfaceStyle, rng: random.Random, *, group: bool = True
) -> str:
    """Write a non-negative decimal with the style's separators and digits."""
    integer_part, _, fraction = format(value, "f").partition(".")
    decimal_separator, thousands_separator = _separators(style.number_format)
    if group and len(integer_part) > 3 and _group_this_number(style, rng):
        integer_part = _group(integer_part, thousands_separator)
    arabic = _use_arabic_digits(style, rng)

    def convert(text: str) -> str:
        return to_arabic_digits(text) if arabic else text

    return convert(integer_part) + (decimal_separator + convert(fraction) if fraction else "")


def format_amount(value: Decimal, style: SurfaceStyle, rng: random.Random) -> str:
    return format_number(value.quantize(Decimal("0.01")), style, rng)


def format_quantity(value: Decimal, style: SurfaceStyle, rng: random.Random) -> str:
    return format_number(value, style, rng, group=False)


def format_percent(rate: Decimal, style: SurfaceStyle, rng: random.Random) -> str:
    number = format_number(rate, style, rng, group=False)
    return f"{number}٪" if any(c in ARABIC_INDIC_DIGITS for c in number) else f"{number}%"


def format_date(value: dt.date, style: SurfaceStyle, rng: random.Random) -> str:
    if style.date_format == "dmy":
        sep = rng.choice("/-.")
        text = f"{value.day:02d}{sep}{value.month:02d}{sep}{value.year}"
        return apply_digits(text, style, rng)
    if style.date_format == "ymd":
        sep = rng.choice("-/")
        text = f"{value.year}{sep}{value.month:02d}{sep}{value.day:02d}"
        return apply_digits(text, style, rng)
    if style.date_format == "textual":
        months = MONTHS_AR if style.language == "ar" else MONTHS_EN
        day = apply_digits(str(value.day), style, rng)
        year = apply_digits(str(value.year), style, rng)
        return f"{day} {months[value.month - 1]} {year}"
    raise ValueError(f"the generator does not write {style.date_format!r} dates")


def format_identifier(value: str, style: SurfaceStyle, rng: random.Random) -> str:
    return apply_digits(value, style, rng)


def format_currency(code: str, style: SurfaceStyle, rng: random.Random) -> str:
    if style.language == "ar":
        if rng.random() < 0.2:
            return code
        return rng.choice(CURRENCY_AR[code])
    return rng.choice(CURRENCY_EN[code])


def canonical_amount(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.01")), "f")


def canonical_quantity(value: Decimal) -> str:
    return format(value.normalize(), "f")


def word_script(text: str) -> Literal["ar", "latin", "digits", "mixed"]:
    has_arabic = any(
        "\u0600" <= c <= "\u06ff" and c not in ARABIC_INDIC_DIGITS + "٪٫٬" for c in text
    )
    has_latin = any(c.isascii() and c.isalpha() for c in text)
    if has_arabic and has_latin:
        return "mixed"
    if has_arabic:
        return "ar"
    if has_latin:
        return "latin"
    return "digits"

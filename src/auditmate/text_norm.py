from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

# Declared in annotation metadata. When a format is declared, parsing is strict: only that
# convention is accepted. When it is not declared, ambiguity is reported, never resolved.
NumberFormat = Literal["dot_decimal", "comma_decimal", "arabic_marks"]
DateFormat = Literal["dmy", "mdy", "ymd", "textual"]

ARABIC_INDIC_DIGITS = "".join(chr(c) for c in range(0x0660, 0x066A))
ARABIC_PERCENT_SIGN = "\u066a"
ARABIC_DECIMAL_SEPARATOR = "\u066b"
ARABIC_THOUSANDS_SEPARATOR = "\u066c"

_DIGIT_TABLE = {ord(c): str(i) for i, c in enumerate(ARABIC_INDIC_DIGITS)}

_DELETE = dict.fromkeys(
    [0x0640, 0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)]
)


def normalise_text(text: str) -> str:
    """NFKC, remove tatweel and bidi controls, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(_DELETE)
    return " ".join(text.split())


def to_western_digits(text: str) -> str:
    """Convert Arabic-Indic digits (U+0660..U+0669) to ASCII digits."""
    return text.translate(_DIGIT_TABLE)


def normalise_identifier(text: str) -> str:
    """Identifier comparison form: digit-script conversion and whitespace removal."""
    return "".join(to_western_digits(normalise_text(text)).split())


# Initial token table. The currency set is an open decision in the requirements.
CURRENCY_TOKENS: dict[str, tuple[str, ...]] = {
    "EGP": ("EGP", "E£", "LE", "ج.م", "جنيه مصري", "جنيه"),
    "USD": ("USD", "US$", "$", "دولار"),
    "EUR": ("EUR", "€", "يورو"),
    "SAR": ("SAR", "ر.س", "ريال"),
    "AED": ("AED", "د.إ", "درهم"),
}

_TOKEN_TO_ISO = {
    normalise_text(token).casefold(): iso
    for iso, tokens in CURRENCY_TOKENS.items()
    for token in tokens
}
_ALTERNATION = "|".join(re.escape(token) for token in sorted(_TOKEN_TO_ISO, key=len, reverse=True))
_LEADING_CURRENCY = re.compile(rf"^(?:{_ALTERNATION})\s*", re.IGNORECASE)
_TRAILING_CURRENCY = re.compile(rf"\s*(?:{_ALTERNATION})$", re.IGNORECASE)


def currency_code(surface: str) -> str | None:
    """Map a rendered currency string to its ISO code, or None if unknown."""
    return _TOKEN_TO_ISO.get(normalise_text(surface).casefold())


def _strip_currency(text: str) -> str:
    """Remove one currency token at the start and one at the end of the string."""
    text = _LEADING_CURRENCY.sub("", text, count=1)
    return _TRAILING_CURRENCY.sub("", text, count=1)


def _parse_amount(text: str, thousands: str, decimal: str) -> set[Decimal]:
    t, d = re.escape(thousands), re.escape(decimal)
    pattern = rf"[+-]?(?:[0-9]+|[0-9]{{1,3}}(?:{t}[0-9]{{3}})+)(?:{d}[0-9]+)?"
    if not re.fullmatch(pattern, text):
        return set()
    cleaned = text.replace(thousands, "").replace(decimal, ".")
    try:
        return {Decimal(cleaned)}
    except InvalidOperation:  # pragma: no cover - the pattern already guarantees a number
        return set()


def amount_candidates(surface: str, number_format: NumberFormat | None = None) -> set[Decimal]:
    """Numeric interpretations of a rendered amount or quantity.

    Currency tokens at either end are ignored.
    - ``dot_decimal``: ',' groups thousands, '.' marks decimals ("1,250.50").
    - ``comma_decimal``: '.' groups thousands, ',' marks decimals ("1.250,50").
    - ``arabic_marks``: U+066C groups thousands, U+066B marks decimals; ASCII separators
      are rejected.
    - undeclared: Arabic marks are unambiguous; ASCII separators are read under both
      conventions, so "1,250" has two candidates.
    """
    text = to_western_digits(_strip_currency(normalise_text(surface)))
    has_arabic_marks = ARABIC_DECIMAL_SEPARATOR in text or ARABIC_THOUSANDS_SEPARATOR in text
    if number_format == "arabic_marks" and re.search(r"[.,]", text):
        return set()
    if number_format == "arabic_marks" or (number_format is None and has_arabic_marks):
        text = text.replace(ARABIC_THOUSANDS_SEPARATOR, ",")
        text = text.replace(ARABIC_DECIMAL_SEPARATOR, ".")
        return _parse_amount(text, thousands=",", decimal=".")
    if number_format == "dot_decimal":
        return _parse_amount(text, ",", ".")
    if number_format == "comma_decimal":
        return _parse_amount(text, ".", ",")
    return _parse_amount(text, ",", ".") | _parse_amount(text, ".", ",")


def rate_candidates(surface: str, number_format: NumberFormat | None = None) -> set[Decimal]:
    """Numeric interpretations of a rendered percentage such as '14%'.

    The canonical value of a rate is the percentage figure: 14 means 14%, not 0.14.
    """
    text = normalise_text(surface)
    for sign in ("%", ARABIC_PERCENT_SIGN):
        text = text.replace(sign, " ")
    return amount_candidates(text, number_format)


_MONTH_NAMES_EN = (
    "january february march april may june july august september october november december"
).split()
_MONTH_NAMES_AR = (
    "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر"
).split()

_MONTH_LOOKUP: dict[str, int] = {}
for _index, (_en, _ar) in enumerate(zip(_MONTH_NAMES_EN, _MONTH_NAMES_AR, strict=True), start=1):
    _MONTH_LOOKUP[_en] = _index
    _MONTH_LOOKUP[_en[:3]] = _index
    _MONTH_LOOKUP[normalise_text(_ar)] = _index
_MONTH_LOOKUP["ابريل"] = 4
_MONTH_LOOKUP["sept"] = 9

_NUMERIC_SHORT = re.compile(r"([0-9]{1,2})[/.\-]([0-9]{1,2})[/.\-]([0-9]{4})")
_YEAR_FIRST = re.compile(r"([0-9]{4})[/.\-]([0-9]{1,2})[/.\-]([0-9]{1,2})")
_TEXTUAL = re.compile(r"([0-9]{1,2})\s+(\S+)\s+([0-9]{4})")


def _safe_date(year: int, month: int, day: int) -> set[date]:
    try:
        return {date(year, month, day)}
    except ValueError:
        return set()


def date_candidates(surface: str, date_format: DateFormat | None = None) -> set[date]:
    """Interpretations of a rendered Gregorian date.

    Declared formats: ``dmy`` and ``mdy`` (numeric, separators '/', '-' or '.'), ``ymd``
    (YYYY first), ``textual`` ('D <month name> YYYY' with Arabic or English month names).
    Undeclared, every format is tried, so "03/04/2026" yields both 3 April and 4 March.
    Hijri dates are out of scope.
    """
    text = to_western_digits(normalise_text(surface))
    found: set[date] = set()
    if date_format in (None, "dmy", "mdy") and (match := _NUMERIC_SHORT.fullmatch(text)):
        first, second, year = map(int, match.groups())
        if date_format in (None, "dmy"):
            found |= _safe_date(year, second, first)
        if date_format in (None, "mdy"):
            found |= _safe_date(year, first, second)
    if date_format in (None, "ymd") and (match := _YEAR_FIRST.fullmatch(text)):
        year, month, day = map(int, match.groups())
        found |= _safe_date(year, month, day)
    if date_format in (None, "textual") and (match := _TEXTUAL.fullmatch(text)):
        month = _MONTH_LOOKUP.get(match.group(2).casefold())
        if month is not None:
            found |= _safe_date(int(match.group(3)), month, int(match.group(1)))
    return found

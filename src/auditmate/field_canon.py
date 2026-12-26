from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from auditmate.ocr_metrics import fold_text, normalize_whitespace

KIND_BY_FIELD: dict[str, str] = {
    "invoice_number": "id",
    "po_number": "id",
    "delivery_number": "id",
    "invoice_date": "date",
    "due_date": "date",
    "po_date": "date",
    "delivery_date": "date",
    "requested_delivery_date": "date",
    "subtotal": "amount",
    "tax_total": "amount",
    "total": "amount",
    "currency": "currency",
    "vendor_name": "name",
    "buyer_name": "name",
    "vendor_address": "address",
    "buyer_address": "address",
}
CRITICAL_FIELDS: tuple[str, ...] = tuple(
    f for f, k in KIND_BY_FIELD.items() if k in {"id", "date", "amount", "currency", "name"}
)
SHORT_FIELD_MAX_CHARS = 16

_MONTHS: dict[str, int] = {}
for _num, _names in enumerate(
    [
        ("يناير", "january", "jan"),
        ("فبراير", "february", "feb"),
        ("مارس", "march", "mar"),
        ("أبريل", "april", "apr"),
        ("مايو", "may"),
        ("يونيو", "june", "jun"),
        ("يوليو", "july", "jul"),
        ("أغسطس", "august", "aug"),
        ("سبتمبر", "september", "sept", "sep"),
        ("أكتوبر", "october", "oct"),
        ("نوفمبر", "november", "nov"),
        ("ديسمبر", "december", "dec"),
    ],
    start=1,
):
    for _name in _names:
        _MONTHS[fold_text(_name).lower()] = _num


def kind_of(field: str) -> str:
    """Field kind: id, date, amount, currency, name, address (default: text)."""
    return KIND_BY_FIELD.get(field, "text")


def length_class(surface: str) -> str:
    """``short`` (identifiers, dates, amounts, codes) or ``long`` (names, addresses)."""
    return "short" if len(fold_text(surface)) <= SHORT_FIELD_MAX_CHARS else "long"


def parse_amount(text: str) -> Decimal | None:
    """Parse an amount printed in any digit script and separator style."""
    s = "".join(ch for ch in fold_text(text) if ch in "0123456789.,")
    if not any(ch.isdigit() for ch in s):
        return None
    last = max(s.rfind("."), s.rfind(","))
    if last != -1 and len(s) - last - 1 == 2:
        whole = re.sub(r"[.,]", "", s[:last])
        frac = s[last + 1 :]
    else:
        whole, frac = re.sub(r"[.,]", "", s), "00"
    if not whole:
        return None
    try:
        return Decimal(f"{whole}.{frac}")
    except InvalidOperation:
        return None


def parse_date(text: str) -> str | None:
    """Parse a printed date to ISO ``yyyy-mm-dd``; ``None`` if it cannot be read."""
    folded = fold_text(text).lower()
    month_names = [m for m in re.findall(r"[^\W\d_]+", folded) if m in _MONTHS]
    numbers = re.findall(r"\d+", folded)
    try:
        if month_names:
            years = [n for n in numbers if len(n) == 4]
            days = [n for n in numbers if len(n) <= 2]
            if len(years) != 1 or len(days) != 1:
                return None
            return date(int(years[0]), _MONTHS[month_names[0]], int(days[0])).isoformat()
        if len(numbers) != 3:
            return None
        a, b, c = numbers
        if len(a) == 4:
            return date(int(a), int(b), int(c)).isoformat()
        if len(c) == 4:
            return date(int(c), int(b), int(a)).isoformat()
    except ValueError:
        return None
    return None


def _tokens(text: str) -> list[str]:
    return fold_text(text).split(" ") if fold_text(text) else []


def surface_match(hypothesis: str, surface: str) -> bool:
    """Exact match to the printed surface (whitespace-normalised only)."""
    return normalize_whitespace(hypothesis) == normalize_whitespace(surface)


def canonical_match(field: str, hypothesis: str, value: str, surface: str) -> tuple[bool, bool]:
    """(canonical exact, canonical exact accepting reversed word order).

    The second element differs from the first only for text-like fields (names,
    addresses), where it also accepts the exact reversal of the word order.
    """
    kind = kind_of(field)
    if kind == "amount":
        parsed = parse_amount(hypothesis)
        ok = parsed is not None and parsed == Decimal(value)
        return ok, ok
    if kind == "date":
        ok = parse_date(hypothesis) == value
        return ok, ok
    if kind == "id":
        ok = fold_text(hypothesis) == fold_text(value)
        return ok, ok
    if kind == "currency":
        hyp = fold_text(hypothesis)
        ok = hyp in {fold_text(value), fold_text(surface)}
        return ok, ok
    hyp, ref = _tokens(hypothesis), _tokens(value)
    strict = bool(hyp) and hyp == ref
    return strict, strict or (bool(hyp) and hyp[::-1] == ref)

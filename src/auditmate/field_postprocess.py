from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from auditmate.field_canon import kind_of, parse_amount, parse_date
from auditmate.ocr_metrics import fold_text

RULES = (
    "amount_group_reversal",
    "amount_separator",
    "id_spacing",
    "id_lookalike",
    "currency_lexicon",
)
STATUSES = ("unchanged", "corrected", "needs_review")
RULE_VERSION = "1"

_ARABIC_INDIC = set("٠١٢٣٤٥٦٧٨٩")
_SEPARATORS = ".,٫٬،»'’′:;"
_AMOUNT_TAIL = re.compile(rf"^(.*\d)\s*[{re.escape(_SEPARATORS)}]\s*(\d{{2}})\s*$")

# Currency lexicon: unambiguous codes, symbols and names, matched after removing case,
# whitespace and light punctuation (symbols such as $ and € are kept). Unknown strings
# are never mapped, only flagged. Names shared by several currencies are flagged too.
_CURRENCY_ALIASES: dict[str, tuple[str, ...]] = {
    "EGP": ("egp", "e£", "le", "ج.م", "جنيه مصري"),
    "USD": ("usd", "us$", "دولار امريكي"),
    "EUR": ("eur", "€", "يورو"),
    "SAR": ("sar", "ر.س", "ريال سعودي"),
    "AED": ("aed", "د.إ", "درهم اماراتي"),
}
_AMBIGUOUS_CURRENCY_NAMES = ("$", "جنيه", "دولار", "ريال", "درهم")


def _squash(text: str) -> str:
    return re.sub(r"[\s.,;:'\"|_()\-]+", "", fold_text(text)).lower()


_CURRENCY_LEXICON = {
    _squash(alias): code for code, aliases in _CURRENCY_ALIASES.items() for alias in aliases
}
_AMBIGUOUS_CURRENCY = {_squash(name) for name in _AMBIGUOUS_CURRENCY_NAMES}


@dataclass(frozen=True)
class PostResult:
    raw: str
    corrected: str
    rules: tuple[str, ...]
    status: str
    review_reason: str = ""


def _groups(text: str) -> list[str]:
    return re.findall(r"\d+", fold_text(text))


def _digit_multiset(text: str) -> Counter:
    return Counter(c for c in fold_text(text) if c.isdigit())


def _plausible_amount_shape(groups: list[str]) -> bool:
    """Digit groups that could be an amount: ``1-3 digits, 3-digit groups, [2 decimals]``."""
    if not groups:
        return False
    body = groups[:-1] if len(groups) >= 2 and len(groups[-1]) == 2 else groups
    if not body:
        return False
    if len(body) == 1:
        return True
    return 1 <= len(body[0]) <= 3 and all(len(g) == 3 for g in body[1:])


def _amount_reversal(raw: str) -> tuple[str | None, str]:
    """(reversed amount text or None, note). Needs Arabic-Indic digits in the raw text."""
    if not any(c in _ARABIC_INDIC for c in raw):
        return None, ""
    groups = _groups(raw)
    if len(groups) < 2:
        return None, ""
    reversed_groups = groups[::-1]
    if not _plausible_amount_shape(reversed_groups) or reversed_groups == groups:
        return None, ""
    if _plausible_amount_shape(groups):
        return None, "ambiguous digit-group order"
    if len(reversed_groups[-1]) == 2:
        return "".join(reversed_groups[:-1]) + "." + reversed_groups[-1], ""
    return "".join(reversed_groups), ""


def _amount_separator(raw: str) -> str | None:
    """Normalise the separator before the last two digits when the parser would misread it."""
    folded = fold_text(raw)
    match = _AMOUNT_TAIL.match(folded)
    if not match:
        return None
    head = re.sub(rf"[{re.escape(_SEPARATORS)}\s]", "", match.group(1))
    if not head.isdigit():
        return None
    new = f"{head}.{match.group(2)}"
    old = parse_amount(raw)
    return new if old is None or old != Decimal(new) else None


def _postprocess_amount(raw: str, enabled: frozenset[str]) -> PostResult:
    corrected, rules, reason = raw, [], ""
    reversed_text, note = _amount_reversal(raw)
    if reversed_text is not None and "amount_group_reversal" in enabled:
        corrected, rules = reversed_text, ["amount_group_reversal"]
    else:
        reason = note
        separated = _amount_separator(raw)
        if separated is not None and "amount_separator" in enabled:
            corrected, rules = separated, ["amount_separator"]
    if rules and _digit_multiset(raw) != _digit_multiset(corrected):
        raise AssertionError("amount post-processing must never change the digits")
    folded = fold_text(corrected)
    if not any(c.isdigit() for c in folded):
        reason = "no digits"
    elif re.search(r"[^\W\d_]", folded):
        reason = reason or "letters inside an amount"
    elif parse_amount(corrected) is None:
        reason = reason or "unparseable amount"
    elif not re.search(r"[.,]\d{2}$", folded.replace(" ", "")):
        reason = reason or "no decimal separator"
    if reason:
        return PostResult(raw, corrected, tuple(rules), "needs_review", reason)
    return PostResult(raw, corrected, tuple(rules), "corrected" if rules else "unchanged")


_LOOKALIKE_DIGITS = {"0": "O", "1": "I"}
_LOOKALIKE_LETTERS = {"O": "0", "o": "0", "I": "1", "l": "1"}


def _repair_run(run: str) -> str:
    """Fix 0/O and 1/I/l inside one alphanumeric run whose character class is clear."""
    if len(run) < 2:
        return run
    folded = fold_text(run)
    true_letters = sum(c.isalpha() and c not in _LOOKALIKE_LETTERS for c in folded)
    true_digits = sum(c.isdigit() and c not in _LOOKALIKE_DIGITS for c in folded)
    if true_digits == 0 and true_letters >= 1:
        return "".join(_LOOKALIKE_DIGITS.get(c, c) for c in run)
    if true_letters == 0 and true_digits >= 1:
        return "".join(_LOOKALIKE_LETTERS.get(c, c) for c in run)
    return run


def _id_spacing(raw: str) -> str:
    text = re.sub(r"\s*-\s*", "-", raw.strip())
    return re.sub(r"[.,;:]+$", "", text)


def _postprocess_id(raw: str, enabled: frozenset[str]) -> PostResult:
    corrected, rules = raw, []
    spaced = _id_spacing(corrected)
    if spaced != corrected and "id_spacing" in enabled:
        corrected, rules = spaced, [*rules, "id_spacing"]
    repaired = re.sub(r"[0-9A-Za-z٠-٩]+", lambda m: _repair_run(m.group(0)), corrected)
    if repaired != corrected and "id_lookalike" in enabled:
        corrected, rules = repaired, [*rules, "id_lookalike"]
    reason = ""
    if not any(c.isdigit() for c in fold_text(corrected)):
        reason = "identifier has no digits"
    elif re.search(r"\s", corrected.strip()):
        reason = "whitespace inside identifier"
    if reason:
        return PostResult(raw, corrected, tuple(rules), "needs_review", reason)
    return PostResult(raw, corrected, tuple(rules), "corrected" if rules else "unchanged")


def _postprocess_date(raw: str) -> PostResult:
    if parse_date(raw) is None:
        return PostResult(raw, raw, (), "needs_review", "unparseable date")
    return PostResult(raw, raw, (), "unchanged")


def _postprocess_currency(raw: str, enabled: frozenset[str]) -> PostResult:
    key = _squash(raw)
    code = _CURRENCY_LEXICON.get(key)
    if code is None:
        reason = "ambiguous currency name" if key in _AMBIGUOUS_CURRENCY else "unknown currency"
        return PostResult(raw, raw, (), "needs_review", reason)
    if raw.strip() == code or "currency_lexicon" not in enabled:
        return PostResult(raw, raw, (), "unchanged")
    return PostResult(raw, code, ("currency_lexicon",), "corrected")


def postprocess_field(field: str, raw: str, enabled: Iterable[str] | None = None) -> PostResult:
    """Post-process one recognised field value; the raw text is always preserved.

    ``enabled`` limits which rules may fire (default: all of :data:`RULES`); review
    flags do not depend on it. Used to measure each rule in isolation.
    """
    active = frozenset(RULES if enabled is None else enabled)
    unknown = active - set(RULES)
    if unknown:
        raise ValueError(f"unknown rule(s): {sorted(unknown)}")
    kind = kind_of(field)
    if not raw.strip():
        return PostResult(raw, raw, (), "needs_review", "empty output")
    if kind == "amount":
        return _postprocess_amount(raw, active)
    if kind == "id":
        return _postprocess_id(raw, active)
    if kind == "date":
        return _postprocess_date(raw)
    if kind == "currency":
        return _postprocess_currency(raw, active)
    return PostResult(raw, raw, (), "unchanged")

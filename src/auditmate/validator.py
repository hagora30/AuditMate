from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from auditmate.annotation import (
    COLUMN_KINDS,
    FIELD_KINDS,
    HEADER_FIELDS,
    LINE_COLUMNS,
    RECEIPT_REGION_LABELS,
    Annotation,
    FieldValue,
    ValueKind,
    Word,
)
from auditmate.text_norm import (
    DateFormat,
    NumberFormat,
    amount_candidates,
    currency_code,
    date_candidates,
    normalise_identifier,
    normalise_text,
    rate_candidates,
)

_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


Verdict = Literal["match", "ambiguous", "mismatch"]


@dataclass(frozen=True)
class Issue:
    code: str
    path: str
    message: str
    severity: Literal["error", "warning"] = "error"


def canonical_is_valid(kind: ValueKind, canonical: str) -> bool:
    """Canonical values: decimals as plain strings, ISO dates, ISO currency codes."""
    if kind in ("amount", "quantity", "rate"):
        return _DECIMAL.fullmatch(canonical) is not None
    if kind == "date":
        if _ISO_DATE.fullmatch(canonical) is None:
            return False
        try:
            date.fromisoformat(canonical)
        except ValueError:
            return False
        return True
    if kind == "currency":
        return canonical.isupper() and len(canonical) == 3 and canonical.isalpha()
    return bool(canonical.strip())


def compare_values(
    kind: ValueKind,
    canonical: str,
    surface: str,
    number_format: NumberFormat | None = None,
    date_format: DateFormat | None = None,
) -> Verdict:
    """Compare a canonical value with its rendered surface string.

    ``match``: the canonical value is the only reading of the surface.
    ``ambiguous``: the canonical value is one of several readings (only possible when
    the number or date format is undeclared); nothing is resolved.
    ``mismatch``: the canonical value is not a reading of the surface.
    """
    if kind in ("amount", "quantity"):
        return _verdict(Decimal(canonical), amount_candidates(surface, number_format))
    if kind == "rate":
        return _verdict(Decimal(canonical), rate_candidates(surface, number_format))
    if kind == "date":
        return _verdict(date.fromisoformat(canonical), date_candidates(surface, date_format))
    if kind == "currency":
        return "match" if currency_code(surface) == canonical else "mismatch"
    if kind == "identifier":
        same = normalise_identifier(surface) == normalise_identifier(canonical)
    else:
        same = normalise_text(surface) == normalise_text(canonical)
    return "match" if same else "mismatch"


def _verdict(target: Decimal | date, candidates: set) -> Verdict:
    if target not in candidates:
        return "mismatch"
    return "ambiguous" if len(candidates) > 1 else "match"


def reconstruct_surface(word_ids: list[str], words_by_id: dict[str, Word]) -> str:
    """Texts of the referenced words in logical (reading) order, whitespace-normalised.

    The order in which ``word_ids`` is listed is irrelevant; ``reading_order`` decides.
    """
    words = sorted((words_by_id[w] for w in word_ids), key=lambda w: w.reading_order)
    return normalise_text(" ".join(w.text for w in words))


# ------------------------------------------------------------------ validation


def validate_annotation(ann: Annotation) -> list[Issue]:
    issues: list[Issue] = []
    words_by_id = _check_words(ann, issues)
    _check_regions(ann, issues)
    _check_coverage(ann, issues)

    used: dict[str, str] = {}
    header_vocab = HEADER_FIELDS[ann.doc_type]
    for name, value in ann.fields.items():
        path = f"fields.{name}"
        if name not in header_vocab:
            issues.append(Issue("UNKNOWN_FIELD", path, f"{name!r} not valid for {ann.doc_type}"))
            continue
        _check_value(FIELD_KINDS[name], value, path, ann, words_by_id, used, issues)

    column_vocab = LINE_COLUMNS[ann.doc_type]
    seen_rows: set[int] = set()
    for item in ann.line_items:
        if item.row in seen_rows:
            issues.append(Issue("DUPLICATE_ROW", f"line_items[{item.row}]", "row index repeated"))
        seen_rows.add(item.row)
        if not any(page.page == item.page for page in ann.pages):
            issues.append(
                Issue("UNKNOWN_PAGE", f"line_items[{item.row}]", f"page {item.page} not declared")
            )
        for column, value in item.cells.items():
            path = f"line_items[{item.row}].cells.{column}"
            if column not in column_vocab:
                issues.append(
                    Issue("UNKNOWN_COLUMN", path, f"{column!r} not valid for {ann.doc_type}")
                )
                continue
            _check_value(COLUMN_KINDS[column], value, path, ann, words_by_id, used, issues)
    return issues


def _check_words(ann: Annotation, issues: list[Issue]) -> dict[str, Word]:
    pages = {}
    for page in ann.pages:
        if page.page in pages:
            issues.append(Issue("DUPLICATE_PAGE", f"pages[{page.page}]", "page repeated"))
        pages[page.page] = page

    if ann.label_coverage.words == "absent" and ann.words:
        issues.append(Issue("WORDS_PRESENT_BUT_ABSENT", "words", "coverage says words are absent"))

    words_by_id: dict[str, Word] = {}
    orders: set[tuple[int, int]] = set()
    for word in ann.words:
        path = f"words[{word.id}]"
        if word.id in words_by_id:
            issues.append(Issue("DUPLICATE_WORD_ID", path, "word id repeated"))
            continue
        words_by_id[word.id] = word
        page = pages.get(word.page)
        if page is None:
            issues.append(Issue("UNKNOWN_PAGE", path, f"page {word.page} not declared"))
        else:
            x0, y0, x1, y1 = word.bbox
            if x0 < 0 or y0 < 0 or x1 > page.width or y1 > page.height:
                issues.append(
                    Issue(
                        "BBOX_OUT_OF_PAGE", path, f"{word.bbox} outside {page.width}x{page.height}"
                    )
                )
        key = (word.page, word.reading_order)
        if key in orders:
            issues.append(Issue("DUPLICATE_READING_ORDER", path, "reading_order repeated on page"))
        orders.add(key)
    return words_by_id


def _check_regions(ann: Annotation, issues: list[Issue]) -> None:
    pages = {page.page: page for page in ann.pages}
    if ann.label_coverage.regions == "absent" and ann.regions:
        issues.append(
            Issue("REGIONS_PRESENT_BUT_ABSENT", "regions", "coverage says regions are absent")
        )
    seen: set[str] = set()
    for region in ann.regions:
        path = f"regions[{region.id}]"
        if region.id in seen:
            issues.append(Issue("DUPLICATE_REGION_ID", path, "region id repeated"))
        seen.add(region.id)
        page = pages.get(region.page)
        if page is None:
            issues.append(Issue("UNKNOWN_PAGE", path, f"page {region.page} not declared"))
        else:
            x0, y0, x1, y1 = region.bbox
            if x0 < 0 or y0 < 0 or x1 > page.width or y1 > page.height:
                issues.append(
                    Issue(
                        "BBOX_OUT_OF_PAGE",
                        path,
                        f"{region.bbox} outside {page.width}x{page.height}",
                    )
                )
        if ann.doc_type == "receipt" and region.label not in RECEIPT_REGION_LABELS:
            issues.append(
                Issue(
                    "UNKNOWN_REGION_LABEL",
                    path,
                    f"{region.label!r} is not one of {list(RECEIPT_REGION_LABELS)}",
                )
            )


def scorable_region_metrics(ann: Annotation) -> set[str]:
    """Region metrics that coverage allows for this document.

    ``annotated``: recall and precision. ``partial``: recall only, because a predicted
    region without a matching annotation may simply be unannotated. ``absent``: none.
    """
    coverage = ann.label_coverage.regions
    if coverage == "annotated":
        return {"recall", "precision"}
    if coverage == "partial":
        return {"recall"}
    return set()


def is_confirmed_absent(ann: Annotation, label: str) -> bool:
    """True only if the annotation guarantees that no region with ``label`` exists."""
    return ann.label_coverage.regions == "annotated" and not any(
        region.label == label for region in ann.regions
    )


def _check_coverage(ann: Annotation, issues: list[Issue]) -> None:
    coverage = ann.label_coverage
    vocab = HEADER_FIELDS[ann.doc_type]
    listed = set()
    for name in coverage.annotated_fields:
        if name in listed:
            issues.append(
                Issue("DUPLICATE_ANNOTATED_FIELD", "label_coverage", f"{name!r} repeated")
            )
        listed.add(name)
        if name not in vocab:
            issues.append(
                Issue(
                    "COVERAGE_UNKNOWN_FIELD",
                    "label_coverage",
                    f"{name!r} not valid for {ann.doc_type}",
                )
            )
    for name in ann.fields:
        if name not in listed:
            issues.append(
                Issue(
                    "COVERAGE_FIELD_NOT_ANNOTATED",
                    f"fields.{name}",
                    "field has a value but is not listed in annotated_fields",
                )
            )
    if coverage.line_items == "unknown" and ann.line_items:
        issues.append(
            Issue(
                "COVERAGE_LINE_ITEMS_UNKNOWN", "line_items", "rows present but coverage is unknown"
            )
        )


def _check_value(
    kind: ValueKind,
    value: FieldValue,
    path: str,
    ann: Annotation,
    words_by_id: dict[str, Word],
    used: dict[str, str],
    issues: list[Issue],
) -> None:
    coverage = ann.label_coverage.words
    if coverage == "absent":
        if value.word_ids:
            issues.append(Issue("WORD_IDS_WITHOUT_WORDS", path, "word_ids given but words absent"))
    elif not value.word_ids:
        if coverage == "ground_truth":
            issues.append(Issue("MISSING_WORD_IDS", path, "ground-truth words require word_ids"))
    else:
        _check_word_references(value, path, words_by_id, used, issues)

    if not canonical_is_valid(kind, value.value):
        issues.append(
            Issue("CANONICAL_INVALID", path, f"{value.value!r} is not a valid canonical {kind}")
        )
    else:
        verdict = compare_values(
            kind, value.value, value.surface, ann.meta.number_format, ann.meta.date_format
        )
        if verdict == "mismatch":
            issues.append(
                Issue(
                    "VALUE_MISMATCH",
                    path,
                    f"surface {value.surface!r} does not read as canonical "
                    f"{value.value!r} ({kind})",
                )
            )
        elif verdict == "ambiguous":
            what = "date" if kind == "date" else "number"
            issues.append(
                Issue(
                    f"AMBIGUOUS_{what.upper()}_FORMAT",
                    path,
                    f"surface {value.surface!r} has several readings and no {what} format is "
                    "declared; the canonical value is not verified",
                    severity="warning",
                )
            )


def _check_word_references(
    value: FieldValue,
    path: str,
    words_by_id: dict[str, Word],
    used: dict[str, str],
    issues: list[Issue],
) -> None:
    resolvable = True
    for word_id in value.word_ids:
        if word_id not in words_by_id:
            issues.append(Issue("UNKNOWN_WORD_ID", path, f"word {word_id!r} does not exist"))
            resolvable = False
        elif word_id in used:
            issues.append(
                Issue("WORD_REUSED", path, f"word {word_id!r} already belongs to {used[word_id]}")
            )
        else:
            used[word_id] = path
    if resolvable:
        rebuilt = reconstruct_surface(value.word_ids, words_by_id)
        if rebuilt != normalise_text(value.surface):
            issues.append(
                Issue(
                    "SURFACE_WORD_MISMATCH",
                    path,
                    f"surface {value.surface!r} but words read {rebuilt!r}",
                )
            )

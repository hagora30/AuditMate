from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

CSS_DPI = 96
OUTPUT_DPI = 200
SCALE = OUTPUT_DPI / CSS_DPI  # A4 794x1123 CSS px -> 1654x2340 px
OVERLAP_LIMIT = 0.25  # intersection above this share of the smaller box is a defect
LINE_OVERLAP = 0.5  # vertical overlap needed to share a line, as a share of the smaller height
_EPS = 1e-6  # absorbs floating-point noise before rounding


@dataclass(frozen=True)
class PageSize:
    width: int
    height: int


@dataclass(frozen=True)
class WordBox:
    """Axis-aligned pixel box ``[x0, y0, x1, y1]``, origin top-left, ``x1``/``y1`` exclusive."""

    id: str
    page: int
    x0: int
    y0: int
    x1: int
    y1: int
    block: str | None = None
    lines: int = 1  # visual line boxes the word occupies; more than one means it wrapped

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(self.width, 0) * max(self.height, 0)

    @property
    def bbox(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass(frozen=True)
class Geometry:
    pages: tuple[PageSize, ...]
    words: tuple[WordBox, ...]


@dataclass(frozen=True)
class GeometryIssue:
    code: str
    path: str
    message: str


class _ExpectedWord(Protocol):
    id: str
    page: int


def _down(value: float) -> int:
    return math.floor(value * SCALE + _EPS)


def _up(value: float) -> int:
    return math.ceil(value * SCALE - _EPS)


def parse_geometry(raw: Mapping[str, Any]) -> Geometry:
    """Convert the page script's report (CSS px) into pixel boxes at the output resolution.

    Expected shape::

        {"pages": [{"width": 794, "height": 1123}],
         "words": [{"id": "w0000", "page": 0, "block": "header",
                    "x0": 10.5, "y0": 20.0, "x1": 80.25, "y1": 41.5}]}

    Raises ``ValueError`` on a malformed report, so a browser-side failure is never
    silently turned into an empty page.
    """
    try:
        pages = tuple(
            PageSize(round(float(p["width"]) * SCALE), round(float(p["height"]) * SCALE))
            for p in raw["pages"]
        )
        words = tuple(
            WordBox(
                id=str(w["id"]),
                page=int(w["page"]),
                x0=_down(float(w["x0"])),
                y0=_down(float(w["y0"])),
                x1=_up(float(w["x1"])),
                y1=_up(float(w["y1"])),
                block=w.get("block"),
                lines=int(w["lines"]),
            )
            for w in raw["words"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed geometry report: {error!r}") from error
    if not pages:
        raise ValueError("malformed geometry report: no pages")
    return Geometry(pages=pages, words=words)


def _vertical_overlap(a: WordBox, b: WordBox) -> int:
    return min(a.y1, b.y1) - max(a.y0, b.y0)


def _shares_line(word: WordBox, reference: WordBox) -> bool:
    smaller = min(word.height, reference.height)
    return smaller > 0 and _vertical_overlap(word, reference) >= smaller * LINE_OVERLAP


def group_lines(words: Iterable[WordBox]) -> dict[str, int]:
    """Assign each word a 1-based visual line number, top to bottom across all pages.

    A word joins a line when it overlaps that line's reference word (its shortest word)
    vertically by at least half of the smaller height. Comparing against the shortest
    word keeps a tall word with a short neighbour on one line without letting it pull the
    next row in. Words are visited in a fixed order, so the result does not depend on
    input order.
    """
    result: dict[str, int] = {}
    counter = 0
    ordered = list(words)
    for page in sorted({w.page for w in ordered}):
        on_page = sorted(
            (w for w in ordered if w.page == page),
            key=lambda w: (w.y0 + w.y1, w.x0, w.id),
        )
        groups: list[list[WordBox]] = []
        for word in on_page:
            best: tuple[int, list[WordBox]] | None = None
            for group in groups:
                reference = min(group, key=lambda w: (w.height, w.x0, w.id))
                if _shares_line(word, reference):
                    overlap = _vertical_overlap(word, reference)
                    if best is None or overlap > best[0]:
                        best = (overlap, group)
            if best is None:
                groups.append([word])
            else:
                best[1].append(word)
        groups.sort(key=lambda g: (sum(w.y0 + w.y1 for w in g) / len(g), min(w.x0 for w in g)))
        for group in groups:
            counter += 1
            for word in group:
                result[word.id] = counter
    return result


def _intersection(a: WordBox, b: WordBox) -> int:
    width = min(a.x1, b.x1) - max(a.x0, b.x0)
    height = min(a.y1, b.y1) - max(a.y0, b.y0)
    return width * height if width > 0 and height > 0 else 0


def check_geometry(
    expected: Sequence[_ExpectedWord], geometry: Geometry, *, expected_pages: int | None = None
) -> list[GeometryIssue]:
    """Compare the measured boxes with the words the generator meant to draw.

    Codes: ``PAGE_COUNT``, ``DUPLICATE_WORD``, ``MISSING_WORD``, ``EXTRA_WORD``,
    ``PAGE_MISMATCH``, ``EMPTY_BOX``, ``OVERFLOW``, ``OVERLAP``.
    """
    issues: list[GeometryIssue] = []
    if expected_pages is not None and len(geometry.pages) != expected_pages:
        issues.append(
            GeometryIssue(
                "PAGE_COUNT", "pages", f"{len(geometry.pages)} measured, {expected_pages} expected"
            )
        )

    seen: dict[str, WordBox] = {}
    for box in geometry.words:
        if box.id in seen:
            issues.append(GeometryIssue("DUPLICATE_WORD", box.id, "measured more than once"))
        seen[box.id] = box
    wanted = {w.id: w for w in expected}
    for word_id in wanted:
        if word_id not in seen:
            issues.append(GeometryIssue("MISSING_WORD", word_id, "no measured box"))
    for word_id in seen:
        if word_id not in wanted:
            issues.append(GeometryIssue("EXTRA_WORD", word_id, "measured but not expected"))

    for word_id, box in seen.items():
        if word_id in wanted and box.page != wanted[word_id].page:
            issues.append(
                GeometryIssue(
                    "PAGE_MISMATCH", word_id, f"on page {box.page}, expected {wanted[word_id].page}"
                )
            )
        if box.lines > 1:
            issues.append(GeometryIssue("WRAPPED_WORD", word_id, f"{box.lines} lines"))
        if box.width <= 0 or box.height <= 0:
            issues.append(GeometryIssue("EMPTY_BOX", word_id, f"{box.bbox}"))
            continue
        if not 0 <= box.page < len(geometry.pages):
            issues.append(GeometryIssue("PAGE_MISMATCH", word_id, f"page {box.page} not rendered"))
            continue
        size = geometry.pages[box.page]
        if box.x0 < 0 or box.y0 < 0 or box.x1 > size.width or box.y1 > size.height:
            issues.append(
                GeometryIssue("OVERFLOW", word_id, f"{box.bbox} outside {size.width}x{size.height}")
            )

    by_page: dict[int, list[WordBox]] = {}
    for box in seen.values():
        if box.area > 0:
            by_page.setdefault(box.page, []).append(box)
    for boxes in by_page.values():
        boxes.sort(key=lambda b: (b.x0, b.id))
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                if b.x0 >= a.x1:
                    break
                shared = _intersection(a, b)
                if shared > OVERLAP_LIMIT * min(a.area, b.area):
                    issues.append(GeometryIssue("OVERLAP", f"{a.id},{b.id}", f"{shared} px"))
    return issues

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

SCRIPT_CLASSES: tuple[str, ...] = (
    "arabic",
    "latin",
    "mixed_ar_en",
    "numeric",
    "other",
)

_TASHKEEL = {chr(c) for c in range(0x064B, 0x0653)} | {"\u0670"}
_TATWEEL = "\u0640"
_ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})
_DIGITS = str.maketrans(
    {chr(0x0660 + i): str(i) for i in range(10)}
    | {chr(0x06F0 + i): str(i) for i in range(10)}
    | {"\u066b": ".", "\u066c": ","}  # Arabic decimal and thousands separators
)


def _is_arabic_letter(ch: str) -> bool:
    cp = ord(ch)
    in_block = (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
    )
    return in_block and unicodedata.category(ch).startswith("L")


def _is_latin_letter(ch: str) -> bool:
    return ch.isalpha() and "LATIN" in unicodedata.name(ch, "")


def _is_digit(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


_BIDI_CONTROLS = {
    "\u061c", "\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d",
    "\u202e", "\u2066", "\u2067", "\u2068", "\u2069",
}  # fmt: skip


def normalize_whitespace(text: str) -> str:
    """NFC, drop invisible bidi control marks, strip and collapse whitespace."""
    text = "".join(ch for ch in unicodedata.normalize("NFC", text) if ch not in _BIDI_CONTROLS)
    return " ".join(text.split())


def fold_text(text: str) -> str:
    """Whitespace-normalise, then apply the Arabic/digit folding described above."""
    text = normalize_whitespace(text)
    text = "".join(ch for ch in text if ch not in _TASHKEEL and ch != _TATWEEL)
    return text.translate(_ALEF_FORMS).translate(_DIGITS)


def classify_script(reference: str) -> str:
    """Classify a reference line: arabic, latin, mixed_ar_en, numeric or other."""
    has_ar = any(_is_arabic_letter(c) for c in reference)
    has_lat = any(_is_latin_letter(c) for c in reference)
    if has_ar and has_lat:
        return "mixed_ar_en"
    if has_ar:
        return "arabic"
    if has_lat:
        return "latin"
    if any(_is_digit(c) for c in reference):
        return "numeric"
    return "other"


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance (unit costs) with a two-row DP."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@dataclass
class ScoreBucket:
    """Running totals for one (script class, view) cell."""

    lines: int = 0
    skipped: int = 0
    char_edits: int = 0
    char_total: int = 0
    word_edits: int = 0
    word_total: int = 0
    exact: int = 0

    def add(
        self,
        ref: str,
        hyp: str,
        best_order: bool = False,
        alt_refs: Sequence[str] = (),
    ) -> None:
        """Score one line.

        With ``best_order`` or ``alt_refs`` the closest candidate reference is used:
        as stored, its token reversal, or an alternative such as the visual
        left-to-right order.
        """
        if not ref:
            self.skipped += 1
            return
        if best_order or alt_refs:
            candidates = [ref, *[a for a in alt_refs if a]]
            if best_order:
                candidates.append(" ".join(ref.split(" ")[::-1]))
            ref = min(candidates, key=lambda c: edit_distance(c, hyp))
        self.lines += 1
        self.char_edits += edit_distance(ref, hyp)
        self.char_total += len(ref)
        ref_w, hyp_w = ref.split(" "), hyp.split(" ") if hyp else []
        self.word_edits += edit_distance(ref_w, hyp_w)
        self.word_total += len(ref_w)
        self.exact += ref == hyp

    @property
    def cer(self) -> float | None:
        return self.char_edits / self.char_total if self.char_total else None

    @property
    def wer(self) -> float | None:
        return self.word_edits / self.word_total if self.word_total else None

    @property
    def exact_match(self) -> float | None:
        return self.exact / self.lines if self.lines else None


@dataclass
class ScriptReport:
    """Per-script-class buckets for the strict and folded views."""

    strict: dict[str, ScoreBucket] = field(default_factory=lambda: defaultdict(ScoreBucket))
    folded: dict[str, ScoreBucket] = field(default_factory=lambda: defaultdict(ScoreBucket))
    ordered: dict[str, ScoreBucket] = field(default_factory=lambda: defaultdict(ScoreBucket))

    def add(self, reference: str, hypothesis: str) -> str:
        """Score one line and return its script class."""
        cls = classify_script(reference)
        views = (
            (self.strict, normalize_whitespace, False),
            (self.folded, fold_text, False),
            (self.ordered, fold_text, True),
        )
        for view, norm, best_order in views:
            for key in (cls, "all"):
                view[key].add(norm(reference), norm(hypothesis), best_order)
        return cls

    def as_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        views = (("strict", self.strict), ("folded", self.folded), ("ordered", self.ordered))
        for view_name, view in views:
            for key in (*SCRIPT_CLASSES, "all"):
                if key not in view:
                    continue
                b = view[key]
                rows.append(
                    {
                        "view": view_name,
                        "script": key,
                        "lines": b.lines,
                        "skipped_empty_ref": b.skipped,
                        "cer": b.cer,
                        "wer": b.wer,
                        "exact_match": b.exact_match,
                        "char_total": b.char_total,
                        "word_total": b.word_total,
                    }
                )
        return rows


def score_pairs(pairs: Iterable[tuple[str, str]]) -> ScriptReport:
    report = ScriptReport()
    for reference, hypothesis in pairs:
        report.add(reference, hypothesis)
    return report

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

FONT_SUFFIXES = {".ttf", ".otf"}
LICENCE_NAMES = re.compile(r"^(ofl|license|licence|copying)", re.IGNORECASE)
OFL_TEXT = re.compile(r"SIL\s+OPEN\s+FONT\s+LICENSE\s+Version\s+1\.1", re.IGNORECASE)
OFL_FIELD = re.compile(
    r"SIL\s+Open\s+Font\s+License|openfontlicense\.org|scripts\.sil\.org/OFL", re.IGNORECASE
)

ARABIC_LETTERS = {"alef": 0x0627, "beh": 0x0628, "meem": 0x0645, "heh": 0x0647, "yeh": 0x064A}
ARABIC_DIGITS = list(range(0x0660, 0x066A))
ARABIC_SEPARATORS = {"decimal U+066B": 0x066B, "thousands U+066C": 0x066C, "percent U+066A": 0x066A}
LATIN = {"A": 0x41, "z": 0x7A, "0": 0x30, "%": 0x25, ".": 0x2E, ",": 0x2C}
SHAPING_FEATURES = [
    "init",
    "medi",
    "fina",
    "isol",
    "rlig",
    "liga",
    "calt",
    "ccmp",
    "locl",
    "mark",
    "mkmk",
    "curs",
    "kern",
]


@dataclass
class FontReport:
    path: Path
    family: str = "?"
    subfamily: str = "?"
    version: str = "?"
    copyright: str = ""
    licence_field: str = ""
    licence_url: str = ""
    variable: bool = False
    missing: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    sha256: str = ""
    licence_files: list[str] = field(default_factory=list)
    licence_file_is_ofl: bool = False

    @property
    def font_says_ofl(self) -> bool:
        return bool(OFL_FIELD.search(self.licence_field + " " + self.licence_url))

    @property
    def status(self) -> str:
        return "PASS" if self.font_says_ofl and self.licence_file_is_ofl else "CHECK"


def name_value(font, name_id: int) -> str:
    record = font["name"].getName(name_id, 3, 1, 0x409) or font["name"].getName(name_id, 1, 0, 0)
    if record is None:
        for candidate in font["name"].names:
            if candidate.nameID == name_id:
                record = candidate
                break
    return str(record).strip() if record is not None else ""


def covers(cmap: dict[int, str], codepoints: list[int]) -> list[int]:
    return [c for c in codepoints if c not in cmap]


def licence_files_for(folder: Path, root: Path) -> tuple[list[str], bool]:
    """Licence files in the font's folder or its parents, up to the family folder.

    Distribution zips often keep OFL.txt at the top level and the fonts in a subfolder.
    The search stops at the family folder (the first folder below ``root``): a licence
    file placed in ``root`` itself belongs to no family and is never counted, unless the
    font sits directly in ``root``.
    """
    names, is_ofl = [], False
    current = folder
    while True:
        for path in sorted(current.iterdir()):
            if (
                path.is_file()
                and LICENCE_NAMES.match(path.name)
                and path.suffix.lower() in {"", ".txt", ".md"}
            ):
                names.append(str(path.relative_to(root)))
                is_ofl = is_ofl or bool(
                    OFL_TEXT.search(path.read_text(encoding="utf-8", errors="replace"))
                )
        if current == root or current.parent == root:
            break
        current = current.parent
    return names, is_ofl


def inspect_font(path: Path, root: Path) -> FontReport:
    from fontTools.ttLib import TTFont

    report = FontReport(path=path)
    report.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    font = TTFont(path, lazy=True)
    report.family = name_value(font, 16) or name_value(font, 1) or "?"
    report.subfamily = name_value(font, 17) or name_value(font, 2) or "?"
    report.version = name_value(font, 5)
    report.copyright = name_value(font, 0)
    report.licence_field = name_value(font, 13)
    report.licence_url = name_value(font, 14)
    report.variable = "fvar" in font
    cmap = font.getBestCmap() or {}
    for label, codepoints in (
        ("arabic letters", list(ARABIC_LETTERS.values())),
        ("arabic-indic digits", ARABIC_DIGITS),
        ("arabic separators", list(ARABIC_SEPARATORS.values())),
        ("latin A z 0 % . ,", list(LATIN.values())),
    ):
        absent = covers(cmap, codepoints)
        if absent:
            report.missing.append(f"{label}: missing {[f'U+{c:04X}' for c in absent]}")
    if "GSUB" in font:
        report.features = sorted(
            {record.FeatureTag for record in font["GSUB"].table.FeatureList.FeatureRecord}
            & set(SHAPING_FEATURES)
        )
    report.licence_files, report.licence_file_is_ofl = licence_files_for(path.parent, root)
    return report


def format_report(report: FontReport, root: Path) -> str:
    lines = [
        f"[{report.status}] {report.path.relative_to(root)}",
        f"    family: {report.family} / {report.subfamily}   version: {report.version}   variable: {report.variable}",
        f"    copyright field: {report.copyright[:110]}",
        f"    licence field  : {report.licence_field[:110]!r}",
        f"    licence URL    : {report.licence_url[:110]!r}",
        f"    font says OFL  : {report.font_says_ofl}",
        f"    licence files found (font folder and parents): {report.licence_files or 'NONE'}   contains OFL 1.1 text: {report.licence_file_is_ofl}",
        f"    glyph coverage : {'complete for Arabic letters, digits, separators and Latin' if not report.missing else report.missing}",
        f"    shaping features declared: {report.features}",
        f"    sha256: {report.sha256}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--font-dir", type=Path, default=Path("data/font_candidates"))
    args = parser.parse_args()
    if not args.font_dir.is_dir():
        print(f"Folder not found: {args.font_dir}")
        return 2
    try:
        import fontTools  # noqa: F401
    except ModuleNotFoundError:
        print("Missing package: fonttools. Run: python -m pip install fonttools")
        return 2
    fonts = sorted(p for p in args.font_dir.rglob("*") if p.suffix.lower() in FONT_SUFFIXES)
    if not fonts:
        print(f"No .ttf or .otf files under {args.font_dir}")
        return 2
    blocks = [format_report(inspect_font(path, args.font_dir), args.font_dir) for path in fonts]
    full = sum("complete for Arabic" in b for b in blocks)
    summary = (
        f"{len(fonts)} font files checked; licence PASS={sum(b.startswith('[PASS]') for b in blocks)}; "
        f"complete Arabic and Latin coverage={full}"
    )
    text = "\n\n".join([*blocks, summary])
    (args.font_dir / "font_check.txt").write_text(text, encoding="utf-8")
    print(
        text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
            sys.stdout.encoding or "utf-8"
        )
    )
    print(f"\nreport: {args.font_dir / 'font_check.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

PAGE_W, PAGE_H = 794, 1123  # A4 at 96 CSS dpi
DPI = 200
DPR = DPI / 96
SYSTEM_FONTS = ["Segoe UI", "Tahoma", "Arial"]
ZWNJ = "\u200c"
PRESENTATION_FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufeff]")
ARABIC_LETTERS = re.compile("[\u0621-\u064a]")

# ------------------------------------------------------------------ content

AR_LINE = "فاتورة ضريبية رقم ١٢٣٤ بتاريخ ٠٣/٠٣/٢٠٢٦"
AR_MIXED = "المورد شركة النور Al Noor Trading Co للتجارة العامة"
AR_HEADERS = ["م", "الصنف", "الكمية", "السعر", "الإجمالي"]
AR_ROWS = [
    ["١", "ورق A4 80 جم", "٢", "٢٥٫٠٠", "٥٠٫٠٠"],
    ["٢", "قلم حبر جاف", "١٠", "٣٫٥٠", "٣٥٫٠٠"],
    ["٣", "ملف Box File", "٥", "١٢٫٠٠", "٦٠٫٠٠"],
]
EN_LINE = "Tax invoice no 1234 dated 03/03/2026"
EN_HEADERS = ["No", "Item", "Qty", "Price", "Total"]
EN_ROWS = [
    ["1", "A4 paper 80 g", "2", "25.00", "50.00"],
    ["2", "Ballpoint pen", "10", "3.50", "35.00"],
    ["3", "Box file", "5", "12.00", "60.00"],
]
SPECIMEN = "مرحبا بكم في فاتورة التجربة ٠١٢٣٤٥٦٧٨٩"
JOIN_WORD = "مرحبا"


class Builder:
    """Builds HTML in which every word is its own span with a stable id."""

    def __init__(self) -> None:
        self.words: dict[str, str] = {}

    def line(self, text: str, **attrs: str) -> str:
        spans = []
        for token in text.split():
            word_id = f"w{len(self.words):04d}"
            self.words[word_id] = token
            spans.append(f'<span class="w" data-id="{word_id}">{html.escape(token)}</span>')
        extra = "".join(f' data-{k}="{html.escape(v)}"' for k, v in attrs.items())
        return f'<div class="line"{extra}>{" ".join(spans)}</div>'

    def table(self, name: str, headers: list[str], rows: list[list[str]]) -> str:
        def cells(values: list[str], row: int) -> str:
            out = []
            for col, value in enumerate(values):
                spans = []
                for token in value.split():
                    word_id = f"w{len(self.words):04d}"
                    self.words[word_id] = token
                    spans.append(f'<span class="w" data-id="{word_id}">{html.escape(token)}</span>')
                out.append(
                    f'<td data-table="{name}" data-row="{row}" data-col="{col}">{" ".join(spans)}</td>'
                )
            return "".join(out)

        body = "".join(f"<tr>{cells(r, i + 1)}</tr>" for i, r in enumerate(rows))
        return f"<table><tr>{cells(headers, 0)}</tr>{body}</table>"


def build_html(font_names: list[str], font_faces: str) -> tuple[str, dict[str, str]]:
    b = Builder()
    stack = ", ".join(f'"{n}"' for n in [*font_names, *SYSTEM_FONTS]) + ", sans-serif"
    page0 = (
        '<div class="page rtl" data-page="0">'
        + b.line("شركة النور للتجارة", role="title")
        + b.line(AR_LINE, role="rtl-line")
        + b.line(AR_MIXED, role="mixed-line")
        + b.table("ar", AR_HEADERS, AR_ROWS)
        + b.line("الإجمالي ١٤٥٫٠٠ جنيه", role="total")
        + "</div>"
    )
    page1 = (
        '<div class="page ltr" data-page="1">'
        + b.line("Al Noor Trading", role="title")
        + b.line(EN_LINE, role="ltr-line")
        + b.table("en", EN_HEADERS, EN_ROWS)
        + b.line("Total 145.00 EGP", role="total")
        + "</div>"
    )
    rows = []
    for index, name in enumerate([*font_names, *SYSTEM_FONTS]):
        rows.append(
            f'<div class="spec" data-font="{html.escape(name)}">'
            f'<span class="label">{html.escape(name)}</span>'
            f'<span class="sample" style="font-family:\'{html.escape(name)}\', monospace">{SPECIMEN}</span>'
            f'<span class="join" id="j{index}" style="font-family:\'{html.escape(name)}\', monospace">{JOIN_WORD}</span>'
            f'<span class="nojoin" id="n{index}" style="font-family:\'{html.escape(name)}\', monospace">'
            f"{ZWNJ.join(JOIN_WORD)}</span></div>"
        )
    page2 = f'<div class="page rtl specimen" data-page="2">{"".join(rows)}</div>'
    css = f"""
{font_faces}
@page {{ size: {PAGE_W}px {PAGE_H}px; margin: 0 }}
html, body {{ margin: 0; background: #fff }}
body {{ font-family: {stack}; font-size: 20px; color: #111 }}
.page {{ position: relative; width: {PAGE_W}px; height: {PAGE_H}px; overflow: hidden;
        box-sizing: border-box; padding: 60px; page-break-after: always; break-after: page }}
.rtl {{ direction: rtl }} .ltr {{ direction: ltr }}
.line {{ white-space: nowrap; margin: 18px 0 }}
table {{ border-collapse: collapse; width: 100%; margin: 24px 0 }}
td {{ border: 1px solid #444; padding: 8px 10px; white-space: nowrap }}
.spec {{ margin: 14px 0; white-space: nowrap; font-size: 22px }}
.spec span {{ margin: 0 14px }} .label {{ font-family: monospace; font-size: 14px }}
"""
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{page0}{page1}{page2}</body></html>",
        b.words,
    )


# --------------------------------------------------------------- pure checks


@dataclass
class Result:
    status: str
    name: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.status}] {self.name}: {self.detail}"


def center_x(box: dict) -> float:
    return (box["x0"] + box["x1"]) / 2


def check_boxes(boxes: list[dict]) -> Result:
    bad = [
        b["id"]
        for b in boxes
        if not (0 <= b["x0"] < b["x1"] <= PAGE_W and 0 <= b["y0"] < b["y1"] <= PAGE_H)
    ]
    return Result(
        "PASS" if not bad else "FAIL",
        "word boxes valid",
        f"{len(boxes)} boxes, {len(bad)} invalid {bad[:5]}",
    )


def check_dom_words(boxes: list[dict], expected: dict[str, str]) -> Result:
    page_words = {b["id"]: b["text"] for b in boxes}
    wanted = {k: v for k, v in expected.items() if k in page_words}
    wrong = [k for k, v in wanted.items() if page_words[k] != v]
    missing = [k for k in expected if k not in page_words]
    ok = not wrong and not missing
    return Result(
        "PASS" if ok else "FAIL",
        "DOM words equal generated words",
        f"{len(page_words)} found, {len(wrong)} differ, {len(missing)} missing",
    )


def monotonic(values: list[float], direction: str) -> bool:
    pairs = list(zip(values, values[1:], strict=False))
    return all(a > b for a, b in pairs) if direction == "down" else all(a < b for a, b in pairs)


def check_line_direction(name: str, words: list[dict], direction: str) -> Result:
    xs = [center_x(w) for w in words]
    ok = monotonic(xs, direction)
    expect = "right-to-left" if direction == "down" else "left-to-right"
    return Result(
        "PASS" if ok else "FAIL", name, f"expected {expect}; x centres {[round(x) for x in xs]}"
    )


def check_mixed_line(words: list[dict]) -> Result:
    """Logical order: AR AR AR | LAT LAT LAT LAT | AR AR (RTL paragraph).

    Display: Arabic words run right to left, the Latin run sits to the left of the Arabic
    word before it and reads left to right, and the following Arabic words continue to
    the left of the whole run.
    """
    scripts = ["lat" if re.search("[A-Za-z]", w["text"]) else "ar" for w in words]
    first = scripts.index("lat")
    last = len(scripts) - 1 - scripts[::-1].index("lat")
    before, run, after = words[:first], words[first : last + 1], words[last + 1 :]
    xs = {w["id"]: center_x(w) for w in words}
    checks = {
        "latin run reads left to right": monotonic([xs[w["id"]] for w in run], "up"),
        "arabic before the run reads right to left": monotonic(
            [xs[w["id"]] for w in before], "down"
        ),
        "arabic after the run reads right to left": monotonic([xs[w["id"]] for w in after], "down"),
        "run sits left of the preceding arabic word": xs[before[-1]["id"]]
        > max(xs[w["id"]] for w in run),
        "following arabic sits left of the run": xs[after[0]["id"]] < min(xs[w["id"]] for w in run),
    }
    failed = [k for k, v in checks.items() if not v]
    return Result(
        "PASS" if not failed else "FAIL",
        "mixed Arabic/Latin line bidi order",
        "all five conditions hold" if not failed else f"failed: {failed}",
    )


def cell_centres(words: list[dict]) -> dict[int, list[float]]:
    """Horizontal centre of every table cell, per row, in logical column order."""
    cells: dict[tuple[int, int], list[dict]] = {}
    for w in words:
        cells.setdefault((w["row"], w["col"]), []).append(w)
    rows: dict[int, dict[int, float]] = {}
    for (row, col), items in cells.items():
        centre = (min(w["x0"] for w in items) + max(w["x1"] for w in items)) / 2
        rows.setdefault(row, {})[col] = centre
    return {row: [cols[c] for c in sorted(cols)] for row, cols in sorted(rows.items())}


def check_table_columns(name: str, words: list[dict], direction: str) -> Result:
    """Compare whole cells, not words: a mixed Arabic/Latin cell has words in
    non-monotonic display order, which says nothing about the column order."""
    centres = cell_centres(words)
    bad = [row for row, xs in centres.items() if not monotonic(xs, direction)]
    expect = "first column rightmost" if direction == "down" else "first column leftmost"
    detail = f"{expect}; rows violating: {bad}"
    if bad:
        detail += f"; cell centres of row {bad[0]}: {[round(x) for x in centres[bad[0]]]}"
    return Result("PASS" if not bad else "FAIL", name, detail)


def check_joining(join_width: float, nojoin_width: float, font: str) -> Result:
    differs = abs(join_width - nojoin_width) > 1.0
    return Result(
        "PASS" if differs else "CHECK",
        f"Arabic joining proxy ({font})",
        f"joined width {join_width:.1f}px vs joining-broken width {nojoin_width:.1f}px"
        + ("" if differs else " (identical: shaping may be off or the font lacks Arabic)"),
    )


def normalise(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def analyse_text_layer(text: str, logical_lines: list[str]) -> list[Result]:
    flat = normalise(text)
    results = [
        Result(
            "INFO",
            "PDF text layer size",
            f"{len(flat)} characters, {len(PRESENTATION_FORMS.findall(text))} presentation-form characters "
            f"(before normalisation), {len(ARABIC_LETTERS.findall(flat))} Arabic letters",
        )
    ]
    for line in logical_lines:
        want = normalise(line)
        if want in flat:
            status, detail = "PASS", "found in logical order"
        elif want[::-1] in flat:
            status, detail = (
                "CHECK",
                "found only REVERSED (visual order): the text layer is not in logical order",
            )
        else:
            words = line.split()
            hit = sum(normalise(w) in flat for w in words)
            status, detail = (
                "CHECK",
                f"not found as a sequence; {hit}/{len(words)} individual words found",
            )
        results.append(Result(status, f"PDF text layer: {line[:28]}", detail))
    return results


def compare_rasters(a, b) -> Result:
    import numpy as np

    b = b.resize(a.size)
    x = np.asarray(a.convert("L"), dtype=np.float32) / 255
    y = np.asarray(b.convert("L"), dtype=np.float32) / 255
    mean_diff = float(np.abs(x - y).mean())

    def ink_box(arr):
        ys, xs = np.where(arr < 0.5)
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None

    box_a, box_b = ink_box(x), ink_box(y)
    shift = max(abs(p - q) for p, q in zip(box_a, box_b, strict=True)) if box_a and box_b else -1
    ok = mean_diff < 0.02 and 0 <= shift <= 6
    return Result(
        "PASS" if ok else "CHECK",
        "PNG and PDF layout agree",
        f"mean pixel difference {mean_diff:.4f}; largest ink-box edge shift {shift}px at {DPI} dpi",
    )


# ------------------------------------------------------------- browser steps

JS_WORDS = """
() => [...document.querySelectorAll('.page:not(.specimen) .w')].map(s => {
  const page = s.closest('.page'); const pr = page.getBoundingClientRect();
  const r = s.getBoundingClientRect(); const cell = s.closest('td');
  return {id: s.dataset.id, text: s.textContent, page: Number(page.dataset.page),
          role: s.closest('.line') ? s.closest('.line').dataset.role : null,
          table: cell ? cell.dataset.table : null,
          row: cell ? Number(cell.dataset.row) : null,
          col: cell ? Number(cell.dataset.col) : null,
          x0: r.left - pr.left, y0: r.top - pr.top, x1: r.right - pr.left, y1: r.bottom - pr.top};
})
"""

JS_WIDTHS = """
(word) => [...document.querySelectorAll('.spec')].map((s, i) => ({
  font: s.dataset.font,
  join: document.getElementById('j' + i).getBoundingClientRect().width,
  nojoin: document.getElementById('n' + i).getBoundingClientRect().width,
  arabic_width_named: (() => {
    const t = (stack) => { const c = document.createElement('canvas').getContext('2d');
      c.font = '72px ' + stack; return c.measureText(word).width; };
    return [t('"' + s.dataset.font + '", monospace'), t('"' + s.dataset.font + '", serif')];
  })()
}))
"""


def platform_fonts(client, selector: str) -> str:
    root = client.send("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
    node = client.send("DOM.querySelector", {"nodeId": root, "selector": selector})["nodeId"]
    fonts = client.send("CSS.getPlatformFontsForNode", {"nodeId": node})["fonts"]
    return ", ".join(
        f"{f['familyName']} ({f['glyphCount']} glyphs{', custom' if f.get('isCustomFont') else ''})"
        for f in fonts
    )


def font_faces_from_dir(font_dir: Path | None) -> tuple[list[str], str]:
    if font_dir is None:
        return [], ""
    names, faces = [], []
    for path in sorted(font_dir.glob("*")):
        if path.suffix.lower() in {".ttf", ".otf", ".woff2", ".woff"}:
            names.append(path.stem)
            faces.append(
                f"@font-face {{ font-family: '{path.stem}'; src: url('{path.resolve().as_uri()}') }}"
            )
    return names, "\n".join(faces)


def run(out: Path, font_dir: Path | None) -> list[Result]:
    from PIL import Image, ImageDraw
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    names, faces = font_faces_from_dir(font_dir)
    document, expected = build_html(names, faces)
    (out / "spike.html").write_text(document, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        results.append(Result("INFO", "browser", f"Chromium {browser.version}"))
        context = browser.new_context(
            viewport={"width": PAGE_W, "height": PAGE_H}, device_scale_factor=DPR
        )
        page = context.new_page()
        page.goto((out / "spike.html").resolve().as_uri())
        page.evaluate("document.fonts.ready")
        page.emulate_media(media="print")

        boxes = page.evaluate(JS_WORDS)
        (out / "boxes.json").write_text(
            json.dumps(boxes, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        widths = page.evaluate(JS_WIDTHS, JOIN_WORD)
        try:
            client = context.new_cdp_session(page)
            client.send("DOM.enable")
            client.send("CSS.enable")
            for selector in (".rtl .line[data-role=title] .w", ".ltr .line[data-role=title] .w"):
                results.append(
                    Result(
                        "INFO", f"platform font for {selector}", platform_fonts(client, selector)
                    )
                )
        except Exception as error:  # diagnostic only
            results.append(Result("INFO", "platform font query", f"unavailable: {error}"))

        for index in range(3):
            page.locator(f'.page[data-page="{index}"]').screenshot(
                path=str(out / f"page_{index}.png")
            )
        try:
            page.pdf(path=str(out / "spike.pdf"), print_background=True, prefer_css_page_size=True)
            results.append(
                Result("PASS", "PDF generated", f"{(out / 'spike.pdf').stat().st_size} bytes")
            )
        except Exception as error:
            results.append(Result("FAIL", "PDF generated", str(error)))
        browser.close()

    # --- word boxes and order checks
    results.append(check_dom_words(boxes, expected))
    results.append(check_boxes(boxes))
    by_role = {
        r: [b for b in boxes if b["role"] == r] for r in {b["role"] for b in boxes if b["role"]}
    }
    page0 = [b for b in boxes if b["page"] == 0]
    page1 = [b for b in boxes if b["page"] == 1]
    results.append(
        check_line_direction(
            "Arabic line reads right to left", [b for b in page0 if b["role"] == "rtl-line"], "down"
        )
    )
    results.append(check_mixed_line([b for b in page0 if b["role"] == "mixed-line"]))
    results.append(
        check_line_direction(
            "English line reads left to right", [b for b in page1 if b["role"] == "ltr-line"], "up"
        )
    )
    results.append(
        check_table_columns(
            "Arabic table columns", [b for b in page0 if b["table"] == "ar"], "down"
        )
    )
    results.append(
        check_table_columns("English table columns", [b for b in page1 if b["table"] == "en"], "up")
    )
    del by_role

    # --- shaping proxy and font availability
    for entry in widths:
        named_ok = abs(entry["arabic_width_named"][0] - entry["arabic_width_named"][1]) < 0.5
        results.append(
            Result(
                "INFO",
                f"font usable for Arabic: {entry['font']}",
                "yes" if named_ok else "no (falls back)",
            )
        )
        if named_ok:
            results.append(check_joining(entry["join"], entry["nojoin"], entry["font"]))

    # --- overlays
    for index in range(2):
        image = Image.open(out / f"page_{index}.png").convert("RGB")
        draw = ImageDraw.Draw(image)
        for b in (b for b in boxes if b["page"] == index):
            draw.rectangle(
                [b["x0"] * DPR, b["y0"] * DPR, b["x1"] * DPR, b["y1"] * DPR],
                outline=(220, 30, 30),
                width=2,
            )
        image.save(out / f"page_{index}_overlay.png")

    # --- PDF checks
    pdf_path = out / "spike.pdf"
    if pdf_path.exists():
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(pdf_path))
        results.append(
            Result(
                "PASS" if len(pdf) == 3 else "FAIL",
                "PDF page count",
                f"{len(pdf)} pages (expected 3)",
            )
        )
        text = "\n".join(pdf[i].get_textpage().get_text_range() for i in range(2))
        results.extend(analyse_text_layer(text, [AR_LINE, AR_MIXED, EN_LINE]))
        raster = pdf[0].render(scale=DPI / 72).to_pil().convert("RGB")
        png = Image.open(out / "page_0.png").convert("RGB")
        results.append(compare_rasters(png, raster))
        side = Image.new("RGB", (png.width * 2, png.height), "white")
        side.paste(png, (0, 0))
        side.paste(raster.resize(png.size), (png.width, 0))
        side.save(out / "page_0_png_vs_pdf.png")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("data/spike_g1"))
    parser.add_argument("--font-dir", type=Path, default=None)
    args = parser.parse_args()
    try:
        results = run(args.out, args.font_dir)
    except ModuleNotFoundError as error:
        print(f"Missing package: {error.name}. See the requirements in the file header.")
        return 2
    report = "\n".join(str(r) for r in results)
    (args.out / "report.txt").write_text(report, encoding="utf-8")
    print(
        report.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
            sys.stdout.encoding or "utf-8", errors="replace"
        )
    )
    failed = sum(r.status == "FAIL" for r in results)
    print(
        f"\nreport: {args.out / 'report.txt'}  |  FAIL={failed}  CHECK={sum(r.status == 'CHECK' for r in results)}"
    )
    print(
        "Open and inspect: page_0.png, page_0_overlay.png, page_1.png, page_2.png, page_0_png_vs_pdf.png, spike.pdf"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

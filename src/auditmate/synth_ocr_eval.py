from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from auditmate.ocr_engines import LineRecognizer, build_recognizers
from auditmate.ocr_metrics import ScriptReport, classify_script, normalize_whitespace

REFERENCE_ORDERS = ("logical", "ltr")
LEVELS = ("clean", "mild", "moderate", "severe")


@dataclass(frozen=True)
class SynthLine:
    key: str  # "<doc_id>#p<page>#<line_id>"
    doc_id: str
    doc_type: str
    split: str
    level: str
    template_id: str
    font_id: str
    reference: str
    reference_ltr: str
    image: Image.Image


def load_splits(root: Path) -> dict[str, dict]:
    """The ``documents`` mapping of ``splits.json`` (doc_id -> split metadata)."""
    data = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    return data["documents"]


def select_docs(
    splits: dict[str, dict],
    split: str,
    levels: tuple[str, ...] | None = None,
    limit_docs: int | None = None,
    seed: int = 0,
) -> list[str]:
    """Doc ids in a split, filtered by level, as a seeded deterministic sample."""
    ids = sorted(
        d
        for d, meta in splits.items()
        if meta["split"] == split and (levels is None or meta["degradation_level"] in levels)
    )
    if limit_docs is not None and limit_docs < len(ids):
        ids = sorted(random.Random(seed).sample(ids, limit_docs))
    return ids


def line_reference(words: list[dict], order: str = "logical") -> str:
    """Join one line's word texts in the chosen order."""
    if order == "logical":
        ordered = sorted(words, key=lambda w: w["reading_order"])
    elif order == "ltr":
        ordered = sorted(words, key=lambda w: w["bbox"][0])
    else:
        raise ValueError(f"order must be one of {REFERENCE_ORDERS}, got {order!r}")
    return " ".join(w["text"].strip() for w in ordered if w["text"].strip())


def line_box(words: list[dict], size: tuple[int, int], pad: int = 6) -> tuple[int, int, int, int]:
    """Union of word boxes plus padding, clamped to the page."""
    x0 = min(w["bbox"][0] for w in words) - pad
    y0 = min(w["bbox"][1] for w in words) - pad
    x1 = max(w["bbox"][2] for w in words) + pad
    y1 = max(w["bbox"][3] for w in words) + pad
    width, height = size
    return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


def iter_lines(
    root: Path,
    doc_ids: list[str],
    splits: dict[str, dict],
    order: str = "logical",
    pad: int = 6,
    allow_missing: bool = False,
) -> Iterator[SynthLine]:
    """Yield line crops from the degraded page PNGs of the given documents."""
    for doc_id in doc_ids:
        ann_path = root / "annotations" / f"{doc_id}.json"
        if not ann_path.exists():
            if allow_missing:
                continue
            raise FileNotFoundError(ann_path)
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        meta = splits[doc_id]
        by_line: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for word in ann["words"]:
            by_line[(word["page"], word["line_id"])].append(word)
        pages = {p["page"]: root / p["image"] for p in ann["pages"]}
        open_page: tuple[int, Image.Image] | None = None
        for (page, line_id), words in sorted(by_line.items()):
            reference = line_reference(words, order)
            if not reference:
                continue
            if open_page is None or open_page[0] != page:
                with Image.open(pages[page]) as im:
                    im.load()
                    open_page = (page, im.copy())
            crop = open_page[1].crop(line_box(words, open_page[1].size, pad))
            yield SynthLine(
                key=f"{doc_id}#p{page}#{line_id}",
                doc_id=doc_id,
                doc_type=ann["doc_type"],
                split=meta["split"],
                level=meta["degradation_level"],
                template_id=meta["template_id"],
                font_id=meta["font_id"],
                reference=reference,
                reference_ltr=line_reference(words, "ltr"),
                image=crop,
            )


CSV_COLUMNS = [
    "image",
    "script",
    "engine",
    "reference",
    "hypothesis",
    "error",
    "doc_id",
    "doc_type",
    "split",
    "level",
    "template_id",
    "font_id",
]
LTR_COLUMN = "reference_ltr"


def add_ltr_to_csv(root: Path, lines_csv: Path, out_csv: Path) -> int:
    """Copy ``lines_csv`` adding a ``reference_ltr`` column; no OCR is run.

    The visual left-to-right reference is rebuilt from the annotation for each
    ``<doc>#p<page>#<line_id>`` key. Returns the number of rows written.
    """
    cache: dict[str, dict[tuple[int, str], str]] = {}

    def ltr_for(key: str) -> str:
        doc_id, page, line_id = key.split("#")
        if doc_id not in cache:
            ann = json.loads((root / "annotations" / f"{doc_id}.json").read_text("utf-8"))
            by_line: dict[tuple[int, str], list[dict]] = defaultdict(list)
            for word in ann["words"]:
                by_line[(word["page"], word["line_id"])].append(word)
            cache[doc_id] = {k: line_reference(v, "ltr") for k, v in by_line.items()}
        return cache[doc_id][(int(page[1:]), line_id)]

    n = 0
    with lines_csv.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        fields = [*(reader.fieldnames or []), LTR_COLUMN]
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8-sig") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                row[LTR_COLUMN] = normalize_whitespace(ltr_for(row["image"]))
                writer.writerow(row)
                n += 1
    return n


def run_eval(
    root: Path,
    recognizers: list[LineRecognizer],
    out_dir: Path,
    split: str,
    levels: tuple[str, ...] | None = None,
    limit_docs: int | None = None,
    seed: int = 0,
    order: str = "logical",
    allow_missing: bool = False,
    progress_every: int = 200,
    max_lines: int | None = None,
    add_ltr: bool = False,
) -> dict[tuple[str, str], ScriptReport]:
    """Recognise every selected line crop; write lines.csv and summary.json."""
    splits = load_splits(root)
    doc_ids = select_docs(splits, split, levels, limit_docs, seed)
    if not doc_ids:
        raise ValueError(f"no documents for split={split!r}, levels={levels}")
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[tuple[str, str], ScriptReport] = defaultdict(ScriptReport)
    seconds = {r.name: 0.0 for r in recognizers}
    failures = {r.name: 0 for r in recognizers}
    n = 0
    csv_path = out_dir / "lines.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow([*CSV_COLUMNS, LTR_COLUMN] if add_ltr else CSV_COLUMNS)
        for line in iter_lines(root, doc_ids, splits, order, allow_missing=allow_missing):
            if max_lines is not None and n >= max_lines:
                break
            ref = normalize_whitespace(line.reference)
            for rec in recognizers:
                t0 = time.perf_counter()
                try:
                    hyp, err = rec.recognize(line.image), ""
                except Exception as exc:  # recorded and scored as empty output
                    hyp, err = "", f"{type(exc).__name__}: {exc}"
                seconds[rec.name] += time.perf_counter() - t0
                if err:
                    failures[rec.name] += 1
                    if failures[rec.name] == n + 1 and n + 1 >= 5:
                        raise RuntimeError(
                            f"{rec.name} failed on its first {n + 1} lines; first error: {err}"
                        )
                reports[(rec.name, line.level)].add(line.reference, hyp)
                row = [
                    line.key,
                    classify_script(ref),
                    rec.name,
                    ref,
                    normalize_whitespace(hyp),
                    err,
                    line.doc_id,
                    line.doc_type,
                    line.split,
                    line.level,
                    line.template_id,
                    line.font_id,
                ]
                if add_ltr:
                    row.append(normalize_whitespace(line.reference_ltr))
                writer.writerow(row)
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"{n} lines", file=sys.stderr, flush=True)
    summary = {
        "root": str(root),
        "split": split,
        "levels": list(levels) if levels else None,
        "documents": len(doc_ids),
        "limit_docs": limit_docs,
        "seed": seed,
        "reference_order": order,
        "add_ltr": add_ltr,
        "lines_read": n,
        "max_lines": max_lines,
        "seconds_per_line": {k: (v / n if n else None) for k, v in seconds.items()},
        "failed_lines": failures,
        "results": [
            {"engine": eng, "level": lvl, **row}
            for (eng, lvl), rep in sorted(reports.items())
            for row in rep.as_rows()
        ],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dict(reports)


def format_by_level(reports: dict[tuple[str, str], ScriptReport], view: str = "ordered"):
    def pct(x: float | None) -> str:
        return "  n/a" if x is None else f"{100 * x:5.1f}"

    width = max([len(e) for e, _ in reports] + [6]) + 2
    out = [f"[{view}]  CER%/WER%/exact% per engine, degradation level and script"]
    out.append(
        f"{'engine':<{width}}{'level':<10}{'script':<13}{'lines':>6}"
        f"{'CER':>7}{'WER':>7}{'exact':>7}"
    )
    for (engine, level), rep in sorted(reports.items()):
        for row in rep.as_rows():
            if row["view"] == view:
                out.append(
                    f"{engine:<{width}}{level:<10}{row['script']!s:<13}"
                    f"{row['lines']:>6}{pct(row['cer']):>7}{pct(row['wer']):>7}"
                    f"{pct(row['exact_match']):>7}"
                )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="auditmate.synth_ocr_eval",
        description="Line-crop OCR evaluation on the generated G7 documents.",
    )
    ap.add_argument("root", type=Path, help="dataset folder with splits.json")
    ap.add_argument("--split", default=None, help="e.g. validation or test_seen")
    ap.add_argument("--engines", nargs="+", default=["easyocr"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", choices=LEVELS, default=None)
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference-order", choices=REFERENCE_ORDERS, default="logical")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--max-lines", type=int, default=None, help="smoke runs")
    ap.add_argument(
        "--add-ltr",
        action="store_true",
        help="also write a visual left-to-right reference_ltr column",
    )
    ap.add_argument(
        "--add-ltr-to",
        type=Path,
        default=None,
        metavar="LINES_CSV",
        help="add reference_ltr to an existing lines.csv (no OCR); writes <out>/lines_ltr.csv",
    )
    ap.add_argument("--view", choices=("strict", "folded", "ordered"), default="ordered")
    args = ap.parse_args(argv)
    if args.add_ltr_to is not None:
        out = args.out / "lines_ltr.csv"
        n = add_ltr_to_csv(args.root, args.add_ltr_to, out)
        print(f"wrote {n} rows with reference_ltr to {out}")
        return 0
    if not args.split:
        ap.error("--split is required unless --add-ltr-to is given")
    recs = build_recognizers(args.engines)
    levels = tuple(args.levels) if args.levels else None
    progress = 25 if args.max_lines else 200
    reports = run_eval(
        args.root,
        recs,
        args.out,
        args.split,
        levels,
        args.limit_docs,
        args.seed,
        args.reference_order,
        args.allow_missing,
        progress,
        args.max_lines,
        args.add_ltr,
    )
    print(format_by_level(reports, args.view))
    return 0


if __name__ == "__main__":
    sys.exit(main())

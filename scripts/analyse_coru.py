import csv
import json
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path("data/raw/coru")
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9\u0660-\u0669]")
UUID_PREFIX = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-")
NUMBERED = re.compile(r"^\d+ \(\d+\)$")

lines: list[str] = []


def out(text: str = "") -> None:
    lines.append(text)


def script_kind(text: str) -> str:
    parts = [
        name
        for name, pattern in (("arabic", ARABIC), ("latin", LATIN), ("digit", DIGIT))
        if pattern.search(text)
    ]
    return "+".join(parts) or "other"


def source_kind(name: str) -> str:
    if UUID_PREFIX.match(name):
        return "uuid-named"
    if NUMBERED.match(name):
        return "numbered (e.g. '0 (1)')"
    return "other"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def receipt_stats() -> None:
    out("== Receipt/test.json: per-category box statistics ==")
    data = json.loads((ROOT / "Receipt/test.json").read_text(encoding="utf-8"))
    images = {i["id"]: i for i in data["images"]}
    names = {c["id"]: c["name"] for c in data["categories"]}
    kinds = Counter(source_kind(Path(i["file_name"]).stem) for i in data["images"])
    out(f"image file-name styles: {dict(kinds)}")
    per_category: dict[int, dict[str, list]] = {}
    for annotation in data["annotations"]:
        image = images[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        stats = per_category.setdefault(
            annotation["category_id"], {"image": [], "yc": [], "wr": [], "hr": []}
        )
        stats["image"].append(annotation["image_id"])
        stats["yc"].append((y + h / 2) / image["height"])
        stats["wr"].append(w / image["width"])
        stats["hr"].append(h / image["height"])
    out(f"images in file: {len(images)}")
    for category_id in sorted(per_category):
        stats = per_category[category_id]
        boxes = len(stats["image"])
        containing = len(set(stats["image"]))
        out(
            f"category {category_id} (name {names.get(category_id)!r}): boxes={boxes}, "
            f"images containing={containing}, boxes per containing image={boxes / containing:.2f}, "
            f"median vertical centre={statistics.median(stats['yc']):.2f}, "
            f"median width ratio={statistics.median(stats['wr']):.2f}, "
            f"median height ratio={statistics.median(stats['hr']):.3f}"
        )


def ocr_stats() -> None:
    out("== OCR/test.zip: label statistics (no text printed) ==")
    scripts: Counter = Counter()
    sources: Counter = Counter()
    documents: set[str] = set()
    lengths: list[float] = []
    unparsed = 0
    with_angle_bracket = 0
    with zipfile.ZipFile(ROOT / "OCR/test.zip") as archive:
        label_files = [n for n in archive.namelist() if n.endswith(".txt")]
        for name in label_files:
            raw = archive.read(name).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                text = " ".join(map(str, parsed)) if isinstance(parsed, list) else str(parsed)
            except json.JSONDecodeError:
                unparsed += 1
                text = raw
            scripts[script_kind(text)] += 1
            lengths.append(len(text))
            with_angle_bracket += "<" in text
            document = Path(name).stem.split("_line_")[0]
            documents.add(document)
            sources[source_kind(document)] += 1
    out(f"label files: {len(label_files)}; label files that are not JSON: {unparsed}")
    out(f"distinct source documents (by file-name prefix): {len(documents)}")
    out(f"source styles (lines): {dict(sources)}")
    out(f"script mix of lines: {dict(scripts)}")
    out(
        f"label length: median={statistics.median(lengths)}, "
        f"95th percentile={percentile(lengths, 0.95)}, max={max(lengths)}"
    )
    out(f"lines containing '<': {with_angle_bracket}")


def ie_stats() -> None:
    out("== IE/test.csv: column statistics ==")
    with (ROOT / "IE/test.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out(f"rows: {len(rows)}")
    for column in rows[0]:
        filled = sum(1 for r in rows if (r[column] or "").strip())
        out(f"  {column}: non-empty in {filled} rows")
    classes = Counter(r["class"] for r in rows)
    out(f"item classes ({len(classes)}): {classes.most_common(12)}")
    kinds = Counter(script_kind(r["Item_Name"]) for r in rows)
    out(f"item-name script mix: {dict(kinds)}")


def main() -> None:
    receipt_stats()
    out()
    ocr_stats()
    out()
    ie_stats()
    report = ROOT / "analysis.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("report written to", report)


if __name__ == "__main__":
    main()

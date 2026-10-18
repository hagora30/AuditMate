import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "abdoelsayed/CORU"
OUT = Path("data/raw/coru")
FILES = ["Receipt/labels.txt", "Receipt/test.json", "IE/test.csv", "OCR/test.zip"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TEXT_SUFFIXES = {".txt", ".csv", ".json", ".tsv"}

lines: list[str] = []


def out(text: str = "") -> None:
    lines.append(text)


def describe(name: str, obj: object, depth: int = 0, max_depth: int = 3) -> None:
    pad = "  " * depth
    if isinstance(obj, dict):
        out(f"{pad}{name}: dict, {len(obj)} keys {list(obj)[:12]}")
        if depth < max_depth:
            for key in list(obj)[:5]:
                describe(str(key), obj[key], depth + 1, max_depth)
    elif isinstance(obj, list):
        out(f"{pad}{name}: list, {len(obj)} items")
        if obj and depth < max_depth:
            describe(f"{name}[0]", obj[0], depth + 1, max_depth)
    else:
        out(f"{pad}{name}: {type(obj).__name__} = {str(obj)[:80]!r}")


def inspect_receipt_json(path: Path) -> None:
    out("== Receipt/test.json ==")
    data = json.loads(path.read_text(encoding="utf-8"))
    describe("root", data)
    if not isinstance(data, dict) or not isinstance(data.get("annotations"), list):
        return
    annotations = [a for a in data["annotations"] if isinstance(a, dict)]
    keys = Counter(k for a in annotations[:2000] for k in a)
    out(f"annotation keys (first 2000 of {len(annotations)}): {dict(keys)}")
    per_image = Counter(a.get("image_id") for a in annotations)
    if per_image:
        out(
            f"images with annotations: {len(per_image)}; max boxes on one image: "
            f"{max(per_image.values())}"
        )
    if isinstance(data.get("categories"), list):
        out(f"categories: {data['categories']}")
    images = data.get("images")
    if isinstance(images, list) and images:
        out(f"image record keys: {list(images[0])}; first record: {images[0]}")


def inspect_ie_csv(path: Path) -> None:
    out("== IE/test.csv ==")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out(f"rows: {len(rows)}; columns: {list(rows[0]) if rows else []}")
    for row in rows[:3]:
        out(str(row))


def inspect_ocr_zip(path: Path) -> None:
    out("== OCR/test.zip ==")
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        suffixes = Counter(Path(n).suffix.lower() for n in names)
        out(f"files: {len(names)}; extensions: {dict(suffixes)}")
        out("first names: " + ", ".join(names[:8]))
        out("top-level folders: " + str(sorted({n.split("/")[0] for n in names})[:10]))
        for name in names:
            if Path(name).suffix.lower() in TEXT_SUFFIXES:
                text = archive.read(name).decode("utf-8", errors="replace")
                out(f"-- {name}: first 5 of {len(text.splitlines())} lines --")
                out("\n".join(text.splitlines()[:5]))
                break
        try:
            from PIL import Image
        except ImportError:
            out("(Pillow not installed: image sizes skipped)")
            return
        sample = [n for n in names if Path(n).suffix.lower() in IMAGE_SUFFIXES][:5]
        for name in sample:
            with Image.open(io.BytesIO(archive.read(name))) as image:
                out(f"image {name}: size {image.size}, mode {image.mode}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in FILES:
        paths[name] = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=OUT))
        print("ready:", name)

    out("== Receipt/labels.txt ==")
    out(paths["Receipt/labels.txt"].read_text(encoding="utf-8", errors="replace"))
    inspect_receipt_json(paths["Receipt/test.json"])
    inspect_ie_csv(paths["IE/test.csv"])
    inspect_ocr_zip(paths["OCR/test.zip"])

    report = OUT / "inspection.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("report written to", report)


if __name__ == "__main__":
    main()

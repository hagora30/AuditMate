from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from auditmate.ocr_engines import LineRecognizer, build_recognizers
from auditmate.ocr_metrics import ScriptReport, classify_script, normalize_whitespace

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TABLE_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl"}
IMAGE_COLUMNS = ("image", "image_path", "image_name", "filename", "file_name", "file", "path", "id")
TEXT_COLUMNS = ("text", "label", "transcription", "ground_truth", "gt", "annotation", "caption")


@dataclass(frozen=True)
class Sample:
    key: str  # image path inside the source, POSIX style
    reference: str
    image: Image.Image


class _Source:
    """Uniform read access to a directory or a zip archive."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._zip = zipfile.ZipFile(path) if path.is_file() and path.suffix == ".zip" else None
        if self._zip is None and not path.is_dir():
            raise FileNotFoundError(f"{path} is neither a directory nor a .zip archive")

    def names(self) -> list[str]:
        if self._zip is not None:
            return sorted(n for n in self._zip.namelist() if not n.endswith("/"))
        root = self.path
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    def read(self, name: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(name)
        return (self.path / name).read_bytes()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()


def _is_junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p.startswith(".") or p == "__MACOSX" for p in parts)


def _read_table(raw: bytes, suffix: str) -> list[dict[str, str]]:
    text = raw.decode("utf-8-sig")
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):  # {image_name: text}
            if all(isinstance(v, str) for v in data.values()):
                return [{"image": k, "text": v} for k, v in data.items()]
            for value in data.values():
                if isinstance(value, list):
                    return value
        return data
    delimiter = "\t" if suffix == ".tsv" else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def _pick(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    return next((lowered[c] for c in candidates if c in lowered), None)


def _parse_sidecar(raw: str) -> str:
    """CORU sidecars are JSON lists of word tokens, e.g. ``["Total", "258.77"]``.

    Tokens are joined with single spaces in the stored (box) order. Plain-text
    sidecars are returned stripped.
    """
    raw = raw.strip()
    if raw.startswith("["):
        try:
            tokens = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if isinstance(tokens, list):
            return " ".join(str(t).strip() for t in tokens if str(t).strip())
    return raw


def load_labels(src: _Source, image_names: list[str]) -> dict[str, str]:
    """Return {image name: reference text}, or raise with what was found."""
    names = [n for n in src.names() if not _is_junk(n)]
    sidecars = {n for n in names if n.endswith(".txt")}
    labels: dict[str, str] = {}
    by_sidecar = {str(PurePosixPath(n).with_suffix("")): n for n in sidecars}
    for img in image_names:
        sc = by_sidecar.get(str(PurePosixPath(img).with_suffix("")))
        if sc is not None:
            labels[img] = _parse_sidecar(src.read(sc).decode("utf-8-sig"))
    if len(labels) == len(image_names):
        return labels

    tables = [n for n in names if PurePosixPath(n).suffix.lower() in TABLE_SUFFIXES]
    if len(tables) != 1:
        raise ValueError(
            f"cannot find labels: {len(labels)}/{len(image_names)} images have .txt sidecars "
            f"and {len(tables)} label table(s) were found ({tables[:5]}). "
            "Run the inspect command and tell me the layout."
        )
    rows = _read_table(src.read(tables[0]), PurePosixPath(tables[0]).suffix.lower())
    if not rows:
        raise ValueError(f"label table {tables[0]} is empty")
    columns = list(rows[0].keys())
    img_col, txt_col = _pick(columns, IMAGE_COLUMNS), _pick(columns, TEXT_COLUMNS)
    if img_col is None or txt_col is None:
        raise ValueError(f"label table {tables[0]} has columns {columns}; no image/text pair found")

    by_base: dict[str, str] = {}
    for row in rows:
        by_base[PurePosixPath(str(row[img_col])).name] = str(row[txt_col])
        by_base[PurePosixPath(str(row[img_col])).stem] = str(row[txt_col])
    missing = []
    for img in image_names:
        p = PurePosixPath(img)
        text = by_base.get(p.name, by_base.get(p.stem))
        if text is None:
            missing.append(img)
        else:
            labels[img] = text
    if missing:
        raise ValueError(f"{len(missing)} images have no label in {tables[0]}, e.g. {missing[:3]}")
    return labels


def iter_samples(source: Path, limit: int | None = None) -> Iterator[Sample]:
    src = _Source(source)
    try:
        images = [
            n
            for n in src.names()
            if PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES and not _is_junk(n)
        ]
        labels = load_labels(src, images)
        for n in images[:limit]:
            with Image.open(io.BytesIO(src.read(n))) as im:
                im.load()
                yield Sample(n, labels[n], im.copy())
    finally:
        src.close()


def inspect_source(source: Path, show: int = 8) -> str:
    src = _Source(source)
    try:
        names = [n for n in src.names() if not _is_junk(n)]
        by_suffix: dict[str, int] = {}
        for n in names:
            by_suffix[PurePosixPath(n).suffix.lower() or "(none)"] = (
                by_suffix.get(PurePosixPath(n).suffix.lower() or "(none)", 0) + 1
            )
        lines = [f"{source}: {len(names)} files", f"by suffix: {by_suffix}", "first files:"]
        lines += [f"  {n}" for n in names[:show]]
        for n in names:
            suffix = PurePosixPath(n).suffix.lower()
            if suffix in TABLE_SUFFIXES or suffix == ".txt":
                head = src.read(n).decode("utf-8-sig", errors="replace")[:400]
                lines += [f"head of {n}:", head]
                break
        return "\n".join(lines)
    finally:
        src.close()


def run_baseline(
    source: Path,
    recognizers: list[LineRecognizer],
    out_dir: Path,
    limit: int | None = None,
    progress_every: int = 100,
) -> dict[str, ScriptReport]:
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {r.name: ScriptReport() for r in recognizers}
    seconds = {r.name: 0.0 for r in recognizers}
    n = 0
    with (out_dir / "lines.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "script", "engine", "reference", "hypothesis", "error"])
        for sample in iter_samples(source, limit):
            ref = normalize_whitespace(sample.reference)
            for rec in recognizers:
                t0 = time.perf_counter()
                try:
                    hyp, err = rec.recognize(sample.image), ""
                except Exception as exc:  # recorded and scored as empty output
                    hyp, err = "", f"{type(exc).__name__}: {exc}"
                seconds[rec.name] += time.perf_counter() - t0
                failures = {r.name: 0 for r in recognizers}
                reports[rec.name].add(sample.reference, hyp)
                writer.writerow(
                    [
                        sample.key,
                        classify_script(ref),
                        rec.name,
                        ref,
                        normalize_whitespace(hyp),
                        err,
                    ]
                )
                if err:
                    failures[rec.name] += 1
                    if failures[rec.name] == n + 1 and n + 1 >= 5:
                        raise RuntimeError(
                            f"{rec.name} failed on its first {n + 1} lines; "
                            f"first error: {err}"
                        )
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"{n} lines", file=sys.stderr, flush=True)

    summary = {
        "source": str(source),
        "lines_read": n,
        "limit": limit,
        "seconds_per_line": {k: (v / n if n else None) for k, v in seconds.items()},
        "results": {name: rep.as_rows() for name, rep in reports.items()},
        "failed_lines": failures,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return reports


def format_table(reports: dict[str, ScriptReport]) -> str:
    def pct(x: float | None) -> str:
        return "  n/a" if x is None else f"{100 * x:5.1f}"

    width = max([len(n) for n in reports] + [6]) + 2
    out = []
    for view in ("strict", "folded", "ordered"):
        out.append(f"[{view}]  CER%/WER% by script class (reference-derived)")
        out.append(
            f"{'engine':<{width}}{'script':<13}{'lines':>6}"
            f"{'CER':>7}{'WER':>7}{'exact':>7}"
        )
        for name, rep in reports.items():
            for row in rep.as_rows():
                if row["view"] == view:
                    out.append(
                        f"{name:<{width}}{row['script']!s:<13}{row['lines']:>6}"
                        f"{pct(row['cer']):>7}{pct(row['wer']):>7}"
                        f"{pct(row['exact_match']):>7}"
                    )
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="auditmate.ocr_baseline",
        description="Phase 3a: line-crop OCR recognition baseline on CORU crops.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_in = sub.add_parser("inspect", help="print the structure of the CORU OCR source")
    p_in.add_argument("source", type=Path)
    p_run = sub.add_parser("run", help="run the recognition baseline")
    p_run.add_argument("source", type=Path)
    p_run.add_argument("--engines", nargs="+", default=["tesseract:ara+eng", "easyocr"])
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--limit", type=int, default=None, help="first N lines (smoke runs)")
    p_run.add_argument("--easyocr-model-dir", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "inspect":
        print(inspect_source(args.source))
        return 0
    kwargs = {"easyocr": {"model_dir": args.easyocr_model_dir}} if args.easyocr_model_dir else {}
    recognizers = build_recognizers(args.engines, **kwargs)
    reports = run_baseline(args.source, recognizers, args.out, args.limit)
    print(format_table(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

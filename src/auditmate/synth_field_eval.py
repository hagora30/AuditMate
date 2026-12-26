from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from auditmate.field_canon import (
    CRITICAL_FIELDS,
    canonical_match,
    kind_of,
    length_class,
    surface_match,
)
from auditmate.gate_a import TEST_SPLIT, require_frozen
from auditmate.ocr_engines import LineRecognizer, build_recognizers
from auditmate.ocr_metrics import normalize_whitespace
from auditmate.ocr_stats import bootstrap_mean, paired_bootstrap_mean_diff, score_line
from auditmate.synth_ocr_eval import LEVELS, line_box, load_splits, select_docs

FIELD_METRICS = ("surface_exact", "canonical_exact", "canonical_reordered")
GROUPINGS = ("all", "field", "length_class", "kind", "level")
CSV_COLUMNS = [
    "key",
    "engine",
    "doc_id",
    "doc_type",
    "split",
    "level",
    "template_id",
    "font_id",
    "field",
    "kind",
    "length_class",
    "surface",
    "value",
    "hypothesis",
    "surface_exact",
    "canonical_exact",
    "canonical_reordered",
    "char_edits",
    "char_total",
    "self_check",
    "seconds",
    "error",
    "hardware",
]


@dataclass(frozen=True)
class FieldCrop:
    key: str  # "<doc_id>#<field>"
    doc_id: str
    doc_type: str
    split: str
    level: str
    template_id: str
    font_id: str
    field: str
    kind: str
    length_class: str
    surface: str
    value: str
    image: Image.Image


def resolve_fields(fields: str | Sequence[str]) -> tuple[str, ...] | None:
    """``critical`` -> the preset tuple, ``all`` -> None (every field), else names."""
    if isinstance(fields, str):
        if fields == "critical":
            return CRITICAL_FIELDS
        if fields == "all":
            return None
        return tuple(fields.split(","))
    return tuple(fields)


def iter_field_crops(
    root: Path,
    doc_ids: list[str],
    splits: dict[str, dict],
    fields: str | Sequence[str] = "critical",
    pad: int = 6,
    allow_missing: bool = False,
    skipped: Counter | None = None,
) -> Iterator[FieldCrop]:
    """Yield one crop per single-line annotated field of the given documents."""
    wanted = resolve_fields(fields)
    skipped = skipped if skipped is not None else Counter()
    for doc_id in doc_ids:
        ann_path = root / "annotations" / f"{doc_id}.json"
        if not ann_path.exists():
            if allow_missing:
                continue
            raise FileNotFoundError(ann_path)
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        meta = splits[doc_id]
        words = {w["id"]: w for w in ann["words"]}
        pages = {p["page"]: root / p["image"] for p in ann["pages"]}
        cache: dict[int, Image.Image] = {}
        for name, field in ann["fields"].items():
            if wanted is not None and name not in wanted:
                continue
            members = [words[i] for i in field["word_ids"] if i in words]
            if not members or len(members) != len(field["word_ids"]):
                skipped["missing_words"] += 1
                continue
            if len({(w["page"], w["line_id"]) for w in members}) > 1:
                skipped["multiline"] += 1
                continue
            page = members[0]["page"]
            if page not in cache:
                with Image.open(pages[page]) as im:
                    im.load()
                    cache[page] = im.copy()
            crop = cache[page].crop(line_box(members, cache[page].size, pad))
            yield FieldCrop(
                key=f"{doc_id}#{name}",
                doc_id=doc_id,
                doc_type=ann["doc_type"],
                split=meta["split"],
                level=meta["degradation_level"],
                template_id=meta["template_id"],
                font_id=meta["font_id"],
                field=name,
                kind=kind_of(name),
                length_class=length_class(field["surface"]),
                surface=field["surface"],
                value=field["value"],
                image=crop,
            )


def warm_up(recognizers: list[LineRecognizer]) -> None:
    """One untimed call per engine so lazy model loading is not counted as speed."""
    blank = Image.new("L", (96, 40), 255)
    for rec in recognizers:
        try:
            rec.recognize(blank)
        except Exception:  # a real failure will surface (and be recorded) later
            pass


def run_field_eval(
    root: Path,
    recognizers: list[LineRecognizer],
    out_dir: Path,
    split: str,
    fields: str | Sequence[str] = "critical",
    levels: tuple[str, ...] | None = None,
    limit_docs: int | None = None,
    seed: int = 0,
    allow_missing: bool = False,
    max_fields: int | None = None,
    progress_every: int = 200,
    frozen_config: Path | None = None,
    hardware: str = "cpu",
) -> Path:
    """Recognise every selected field crop; write fields.csv and summary.json.

    A ``test_seen`` run needs ``frozen_config`` and a source tree that still matches
    the frozen commit (see :mod:`auditmate.gate_a`). ``hardware`` labels the device the
    timings come from (``cpu`` or e.g. ``gpu-rtx3050``); CPU and other devices are
    never mixed in one Gate A evaluation.
    """
    if split == TEST_SPLIT:
        require_frozen(frozen_config)
    splits = load_splits(root)
    doc_ids = select_docs(splits, split, levels, limit_docs, seed)
    if not doc_ids:
        raise ValueError(f"no documents for split={split!r}, levels={levels}")
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped: Counter = Counter()
    seconds = {r.name: 0.0 for r in recognizers}
    failures = {r.name: 0 for r in recognizers}
    warm_up(recognizers)
    self_check_failures: list[dict] = []
    n = 0
    csv_path = out_dir / "fields.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        crops = iter_field_crops(root, doc_ids, splits, fields, 6, allow_missing, skipped)
        for crop in crops:
            if max_fields is not None and n >= max_fields:
                break
            self_ok = canonical_match(crop.field, crop.surface, crop.value, crop.surface)[0]
            if not self_ok:
                self_check_failures.append(
                    {"key": crop.key, "surface": crop.surface, "value": crop.value}
                )
            for rec in recognizers:
                t0 = time.perf_counter()
                try:
                    hyp, err = rec.recognize(crop.image), ""
                except Exception as exc:  # recorded and scored as empty output
                    hyp, err = "", f"{type(exc).__name__}: {exc}"
                dt = time.perf_counter() - t0
                seconds[rec.name] += dt
                if err:
                    failures[rec.name] += 1
                    if failures[rec.name] == n + 1 and n + 1 >= 5:
                        raise RuntimeError(
                            f"{rec.name} failed on its first {n + 1} fields; first error: {err}"
                        )
                canon, reordered = canonical_match(crop.field, hyp, crop.value, crop.surface)
                line = score_line(crop.surface, hyp, "ordered")
                writer.writerow(
                    [
                        crop.key,
                        rec.name,
                        crop.doc_id,
                        crop.doc_type,
                        crop.split,
                        crop.level,
                        crop.template_id,
                        crop.font_id,
                        crop.field,
                        crop.kind,
                        crop.length_class,
                        crop.surface,
                        crop.value,
                        normalize_whitespace(hyp),
                        int(surface_match(hyp, crop.surface)),
                        int(canon),
                        int(reordered),
                        line.char_edits if line else 0,
                        line.char_total if line else 0,
                        int(self_ok),
                        f"{dt:.6f}",
                        err,
                        hardware,
                    ]
                )
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"{n} fields", file=sys.stderr, flush=True)
    summary = {
        "root": str(root),
        "split": split,
        "fields": list(resolve_fields(fields) or ["all"]),
        "levels": list(levels) if levels else None,
        "documents": len(doc_ids),
        "limit_docs": limit_docs,
        "seed": seed,
        "fields_read": n,
        "max_fields": max_fields,
        "skipped": dict(skipped),
        "failed_fields": failures,
        "warm_up": True,
        "hardware": hardware,
        "seconds_per_field": {k: (v / n if n else None) for k, v in seconds.items()},
        "self_check_failures": len(self_check_failures),
        "self_check_examples": self_check_failures[:20],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return csv_path


def load_field_rows(paths: list[Path]) -> dict[str, dict[str, dict]]:
    """{engine: {key: row}} from fields.csv files; one engine lives in one file."""
    runs: dict[str, dict[str, dict]] = {}
    owner: dict[str, Path] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                engine = row["engine"]
                if engine in owner and owner[engine] != path:
                    raise ValueError(
                        f"engine {engine!r} appears in both {owner[engine]} and {path}"
                    )
                owner[engine] = path
                book = runs.setdefault(engine, {})
                if row["key"] in book:
                    raise ValueError(f"duplicate field {row['key']!r} for engine {engine!r}")
                book[row["key"]] = row
    return runs


def _group_value(row: dict, grouping: str) -> str:
    return "all" if grouping == "all" else row[grouping]


def analyze_fields(
    paths: list[Path],
    groupings: Sequence[str] = ("all", "field", "length_class"),
    baseline: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    min_items: int = 20,
    cluster_by: str | None = "doc_id",
) -> dict:
    """Exact-match rates with document-level intervals, per engine and group."""
    for g in groupings:
        if g not in GROUPINGS:
            raise ValueError(f"grouping must be one of {GROUPINGS}, got {g!r}")
    runs = load_field_rows(paths)
    keys = sorted(set.intersection(*[set(b) for b in runs.values()])) if runs else []
    if not keys:
        raise ValueError("no fields are shared by every engine")
    first = next(iter(runs.values()))
    dropped = {e: len(b) - len(keys) for e, b in runs.items() if len(b) != len(keys)}
    result: dict = {
        "fields": len(keys),
        "n_boot": n_boot,
        "seed": seed,
        "cluster_by": cluster_by,
        "clusters": len({first[k][cluster_by] for k in keys}) if cluster_by else None,
        "dropped_unshared": dropped,
        "min_items": min_items,
        "intervals": [],
        "differences": [],
    }
    if baseline is not None and baseline not in runs:
        raise ValueError(f"baseline {baseline!r} not found; engines: {sorted(runs)}")
    for grouping in groupings:
        members: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            members[_group_value(first[k], grouping)].append(k)
        for group, ks in sorted(members.items()):
            if len(ks) < min_items:
                continue
            clusters = [first[k][cluster_by] for k in ks] if cluster_by else None
            for engine, book in runs.items():
                row = {"engine": engine, "grouping": grouping, "group": group, "items": len(ks)}
                for metric in FIELD_METRICS:
                    vals = [float(book[k][metric]) for k in ks]
                    p, lo, hi = bootstrap_mean(vals, n_boot, seed, clusters=clusters)
                    row[metric] = {"point": p, "lo": lo, "hi": hi}
                secs = [float(book[k]["seconds"]) for k in ks]
                row["ms_per_field"] = 1000 * sum(secs) / len(secs)
                result["intervals"].append(row)
                if baseline is None or engine == baseline:
                    continue
                diff = {"engine": engine, "baseline": baseline, "grouping": grouping}
                diff.update({"group": group, "items": len(ks)})
                for metric in FIELD_METRICS:
                    a = [float(book[k][metric]) for k in ks]
                    b = [float(runs[baseline][k][metric]) for k in ks]
                    p, lo, hi = paired_bootstrap_mean_diff(a, b, n_boot, seed, clusters=clusters)
                    diff[metric] = {
                        "diff": p,
                        "lo": lo,
                        "hi": hi,
                        "excludes_zero": lo > 0 or hi < 0,
                    }
                result["differences"].append(diff)
    return result


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def _ci(d: dict, key: str = "point") -> str:
    return f"{_pct(d[key])} [{_pct(d['lo'])},{_pct(d['hi'])}]"


def format_field_summary(result: dict) -> str:
    name_w = max([len(r["engine"]) for r in result["intervals"]] + [6]) + 2
    unit = (
        f"{result['clusters']} {result['cluster_by']} clusters"
        if result.get("cluster_by")
        else "fields"
    )
    out = [
        f"fields shared by all engines={result['fields']}  "
        f"bootstrap={result['n_boot']}x "
        f"(95% percentile interval, resampling {unit})"
    ]
    if result["dropped_unshared"]:
        out.append(f"fields dropped because not shared: {result['dropped_unshared']}")
    for grouping in dict.fromkeys(r["grouping"] for r in result["intervals"]):
        out += ["", f"by {grouping}  (exact-match %, canonical = parsed value)"]
        out.append(
            f"{'engine':<{name_w}}{'group':<26}{'n':>5}  {'surface [CI]':<22}"
            f"{'canonical [CI]':<22}{'reordered':>9}{'ms/field':>10}"
        )
        for r in result["intervals"]:
            if r["grouping"] != grouping:
                continue
            out.append(
                f"{r['engine']:<{name_w}}{r['group']:<26}{r['items']:>5}  "
                f"{_ci(r['surface_exact']):<22}{_ci(r['canonical_exact']):<22}"
                f"{_pct(r['canonical_reordered']['point']):>9}{r['ms_per_field']:>10.0f}"
            )
    if result["differences"]:
        out += ["", "paired differences vs baseline (canonical exact, positive = better)"]
        out.append(
            f"{'engine':<{name_w}}{'grouping/group':<34}{'n':>5}  {'d canonical [CI]':<24}excl 0"
        )
        for r in result["differences"]:
            d = r["canonical_exact"]
            flag = "yes" if d["excludes_zero"] else "no"
            label = f"{r['grouping']}/{r['group']}"
            out.append(
                f"{r['engine']:<{name_w}}{label:<34}{r['items']:>5}  {_ci(d, 'diff'):<24}{flag}"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="auditmate.synth_field_eval",
        description="Field-level OCR evaluation on the generated G7 documents.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="recognise field crops and write fields.csv")
    run.add_argument("root", type=Path)
    run.add_argument("--split", required=True)
    run.add_argument("--engines", nargs="+", default=["easyocr"])
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--fields", default="critical", help="critical, all or a,b,c")
    run.add_argument("--levels", nargs="+", choices=LEVELS, default=None)
    run.add_argument("--limit-docs", type=int, default=None)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--allow-missing", action="store_true")
    run.add_argument("--max-fields", type=int, default=None, help="smoke runs")
    run.add_argument("--frozen-config", type=Path, default=None, help="required for test_seen")
    run.add_argument(
        "--hardware", default="cpu", help="device label for timings, e.g. cpu or gpu-name"
    )
    ana = sub.add_parser("analyze", help="exact-match rates with document-level CIs")
    ana.add_argument("csv", nargs="+", type=Path)
    ana.add_argument(
        "--group-by", nargs="+", choices=GROUPINGS, default=["all", "field", "length_class"]
    )
    ana.add_argument("--baseline", default=None)
    ana.add_argument("--n-boot", type=int, default=2000)
    ana.add_argument("--seed", type=int, default=0)
    ana.add_argument("--min-items", type=int, default=20)
    ana.add_argument("--cluster-by", default="doc_id")
    ana.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        levels = tuple(args.levels) if args.levels else None
        progress = 25 if args.max_fields else 200
        path = run_field_eval(
            args.root,
            build_recognizers(args.engines),
            args.out,
            args.split,
            args.fields,
            levels,
            args.limit_docs,
            args.seed,
            args.allow_missing,
            args.max_fields,
            progress,
            args.frozen_config,
            args.hardware,
        )
        print(f"wrote {path}")
        result = analyze_fields([path], min_items=1, n_boot=200)
        print(format_field_summary(result))
        return 0
    result = analyze_fields(
        args.csv,
        args.group_by,
        args.baseline,
        args.n_boot,
        args.seed,
        args.min_items,
        args.cluster_by or None,
    )
    print(format_field_summary(result))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

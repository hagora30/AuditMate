from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from auditmate.ocr_metrics import (
    SCRIPT_CLASSES,
    ScoreBucket,
    classify_script,
    fold_text,
    normalize_whitespace,
)

VIEWS = ("strict", "folded", "ordered")
METRICS = ("cer", "wer", "exact")


@dataclass(frozen=True)
class LineScore:
    """Edit counts for one scored line (reference non-empty after normalisation)."""

    script: str
    char_edits: int
    char_total: int
    word_edits: int
    word_total: int
    exact: int


def score_line(
    reference: str, hypothesis: str, view: str = "ordered"
) -> LineScore | None:
    """Score one line under a view; ``None`` if the reference is empty."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    norm = normalize_whitespace if view == "strict" else fold_text
    bucket = ScoreBucket()
    bucket.add(norm(reference), norm(hypothesis), best_order=(view == "ordered"))
    if bucket.lines == 0:
        return None
    return LineScore(
        classify_script(reference),
        bucket.char_edits,
        bucket.char_total,
        bucket.word_edits,
        bucket.word_total,
        bucket.exact,
    )


def _array(scores: list[LineScore]) -> np.ndarray:
    return np.array(
        [
            [s.char_edits, s.char_total, s.word_edits, s.word_total, s.exact]
            for s in scores
        ],
        dtype=np.int64,
    ).reshape(-1, 5)


def _stat(metric: str, sums: np.ndarray, n: np.ndarray | int) -> np.ndarray:
    """Metric from summed columns [ce, ct, we, wt, ex]; works on (..., 5) arrays."""
    if metric == "cer":
        return sums[..., 0] / np.maximum(sums[..., 1], 1)
    if metric == "wer":
        return sums[..., 2] / np.maximum(sums[..., 3], 1)
    if metric == "exact":
        return sums[..., 4] / n
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def _percentile_ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_ci(
    scores: list[LineScore],
    metric: str = "cer",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper) for a micro-averaged metric over lines."""
    if not scores:
        raise ValueError("no scored lines")
    arr = _array(scores)
    n = len(arr)
    point = float(_stat(metric, arr.sum(axis=0), n))
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        out[start : start + c] = _stat(metric, arr[idx].sum(axis=1), n)
    lo, hi = _percentile_ci(out, alpha)
    return point, lo, hi


def paired_bootstrap_diff(
    a: list[LineScore],
    b: list[LineScore],
    metric: str = "cer",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
) -> tuple[float, float, float]:
    """(a - b point difference, lower, upper) resampling the same lines for both.

    ``a`` and ``b`` must be the same lines in the same order. For CER/WER a
    negative difference means ``a`` is better; for exact match, positive.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired comparison needs equal, non-empty line lists")
    arr_a, arr_b = _array(a), _array(b)
    n = len(arr_a)
    point = float(
        _stat(metric, arr_a.sum(axis=0), n) - _stat(metric, arr_b.sum(axis=0), n)
    )
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        out[start : start + c] = _stat(metric, arr_a[idx].sum(axis=1), n) - _stat(
            metric, arr_b[idx].sum(axis=1), n
        )
    lo, hi = _percentile_ci(out, alpha)
    return point, lo, hi


def load_runs(paths: list[Path]) -> dict[str, dict[str, tuple[str, str]]]:
    """{engine: {image: (reference, hypothesis)}} from one or more lines.csv files."""
    runs: dict[str, dict[str, tuple[str, str]]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                engine = row["engine"]
                book = runs.setdefault(engine, {})
                if row["image"] in book:
                    raise ValueError(
                        f"duplicate line {row['image']!r} for engine {engine!r}"
                    )
                book[row["image"]] = (row["reference"], row["hypothesis"])
    seen: dict[str, Path] = {}
    for path in paths:  # the same engine in two files would silently merge halves
        with path.open(newline="", encoding="utf-8-sig") as fh:
            engines = {r["engine"] for r in csv.DictReader(fh)}
        for engine in engines:
            if engine in seen and seen[engine] != path:
                raise ValueError(
                    f"engine {engine!r} appears in both {seen[engine]} and {path}"
                )
            seen[engine] = path
    return runs


def common_images(runs: dict[str, dict[str, tuple[str, str]]]) -> list[str]:
    """Images present for every engine, in a stable order."""
    sets = [set(book) for book in runs.values()]
    return sorted(set.intersection(*sets)) if sets else []


def scores_by_script(
    runs: dict[str, dict[str, tuple[str, str]]], images: list[str], view: str
) -> dict[str, dict[str, list[LineScore | None]]]:
    """{engine: {script or 'all': [LineScore|None aligned to images]}}."""
    out: dict[str, dict[str, list[LineScore | None]]] = {}
    for engine, book in runs.items():
        per_line = [score_line(*book[img], view=view) for img in images]
        groups: dict[str, list[LineScore | None]] = {"all": per_line}
        for cls in SCRIPT_CLASSES:
            groups[cls] = [s if (s and s.script == cls) else None for s in per_line]
        out[engine] = groups
    return out


def _present(xs: list[LineScore | None]) -> list[LineScore]:
    return [s for s in xs if s is not None]


def summarise(
    paths: list[Path],
    view: str = "ordered",
    n_boot: int = 2000,
    seed: int = 0,
    baseline: str | None = None,
    min_lines: int = 30,
) -> dict:
    """Intervals per engine and script class, plus paired differences to a baseline."""
    runs = load_runs(paths)
    images = common_images(runs)
    if not images:
        raise ValueError("no images are shared by every engine")
    dropped = {
        e: len(b) - len(images) for e, b in runs.items() if len(b) != len(images)
    }
    scored = scores_by_script(runs, images, view)
    result: dict = {
        "view": view,
        "n_boot": n_boot,
        "seed": seed,
        "images": len(images),
        "dropped_unshared": dropped,
        "min_lines": min_lines,
        "intervals": [],
        "differences": [],
    }
    for engine, groups in scored.items():
        for script, xs in groups.items():
            lines = _present(xs)
            if len(lines) < min_lines:
                continue
            row = {"engine": engine, "script": script, "lines": len(lines)}
            for metric in METRICS:
                p, lo, hi = bootstrap_ci(lines, metric, n_boot, seed)
                row[metric] = {"point": p, "lo": lo, "hi": hi}
            result["intervals"].append(row)
    if baseline is not None:
        if baseline not in scored:
            raise ValueError(
                f"baseline {baseline!r} not found; engines: {sorted(scored)}"
            )
        for engine, groups in scored.items():
            if engine == baseline:
                continue
            for script, xs in groups.items():
                base = scored[baseline][script]
                keep = [
                    i
                    for i in range(len(xs))
                    if xs[i] is not None and base[i] is not None
                ]
                if len(keep) < min_lines:
                    continue
                a, b = [xs[i] for i in keep], [base[i] for i in keep]
                row = {
                    "engine": engine,
                    "baseline": baseline,
                    "script": script,
                    "lines": len(keep),
                }
                for metric in METRICS:
                    p, lo, hi = paired_bootstrap_diff(a, b, metric, n_boot, seed)
                    row[metric] = {
                        "diff": p,
                        "lo": lo,
                        "hi": hi,
                        "excludes_zero": lo > 0 or hi < 0,
                    }
                result["differences"].append(row)
    return result


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def _ci(d: dict, key: str = "point") -> str:
    return f"{_pct(d[key])} [{_pct(d['lo'])},{_pct(d['hi'])}]"


def format_summary(result: dict) -> str:
    name_w = max([len(r["engine"]) for r in result["intervals"]] + [6]) + 2
    out = [
        f"view={result['view']}  lines shared by all engines={result['images']}  "
        f"bootstrap={result['n_boot']}x (95% percentile interval, resampling lines)"
    ]
    if result["dropped_unshared"]:
        out.append(f"lines dropped because not shared: {result['dropped_unshared']}")
    head = f"{'engine':<{name_w}}{'script':<13}{'lines':>6}  "
    out.append(head + f"{'CER [95% CI]':<22}{'exact [95% CI]':<22}")
    for r in result["intervals"]:
        out.append(
            f"{r['engine']:<{name_w}}{r['script']:<13}{r['lines']:>6}  "
            f"{_ci(r['cer']):<22}{_ci(r['exact'])}"
        )
    if result["differences"]:
        out += ["", "paired differences vs baseline (CER: negative = engine better)"]
        out.append(head + f"{'dCER [95% CI]':<24}{'excl 0':<8}")
        for r in result["differences"]:
            flag = "yes" if r["cer"]["excludes_zero"] else "no"
            out.append(
                f"{r['engine']:<{name_w}}{r['script']:<13}{r['lines']:>6}  "
                f"{_ci(r['cer'], 'diff'):<24}{flag}"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="auditmate.ocr_stats",
        description="Bootstrap confidence intervals for OCR baseline lines.csv files.",
    )
    ap.add_argument(
        "csv", nargs="+", type=Path, help="lines.csv file(s) from one dataset"
    )
    ap.add_argument("--view", choices=VIEWS, default="ordered")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--baseline", default=None, help="engine name for paired differences"
    )
    ap.add_argument("--min-lines", type=int, default=30)
    ap.add_argument(
        "--json", type=Path, default=None, help="also write results as JSON"
    )
    args = ap.parse_args(argv)
    result = summarise(
        args.csv, args.view, args.n_boot, args.seed, args.baseline, args.min_lines
    )
    print(format_summary(result))
    if args.json:
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
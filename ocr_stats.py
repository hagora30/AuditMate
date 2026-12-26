from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Hashable, Sequence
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
    reference: str,
    hypothesis: str,
    view: str = "ordered",
    reference_ltr: str | None = None,
) -> LineScore | None:
    """Score one line under a view; ``None`` if the reference is empty.

    ``reference_ltr`` only matters in the ``ordered`` view, where it is one more
    candidate reference next to the stored order and its reversal.
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    norm = normalize_whitespace if view == "strict" else fold_text
    alt = (norm(reference_ltr),) if reference_ltr and view == "ordered" else ()
    bucket = ScoreBucket()
    bucket.add(
        norm(reference), norm(hypothesis), best_order=(view == "ordered"), alt_refs=alt
    )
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


# Columns of the per-unit arrays: char_edits, char_total, word_edits, word_total,
# exact, units (1 per line; summed over a cluster it is the cluster's line count).
def _array(scores: Sequence[LineScore]) -> np.ndarray:
    rows = [
        [s.char_edits, s.char_total, s.word_edits, s.word_total, s.exact, 1]
        for s in scores
    ]
    return np.array(rows, dtype=np.int64).reshape(-1, 6)


def _cluster_sum(arr: np.ndarray, clusters: Sequence[Hashable] | None) -> np.ndarray:
    """Sum rows per cluster (first-appearance order); no clusters = one per row."""
    if clusters is None:
        return arr
    if len(clusters) != len(arr):
        raise ValueError("clusters must align with the scored lines")
    index: dict[Hashable, int] = {}
    out = np.zeros((len({*clusters}), arr.shape[1]), dtype=arr.dtype)
    for row, cluster in zip(arr, clusters, strict=True):
        out[index.setdefault(cluster, len(index))] += row
    return out


def _stat(metric: str, sums: np.ndarray) -> np.ndarray:
    """Metric from summed columns; works on (..., 6) arrays."""
    if metric == "cer":
        return sums[..., 0] / np.maximum(sums[..., 1], 1)
    if metric == "wer":
        return sums[..., 2] / np.maximum(sums[..., 3], 1)
    if metric == "exact":
        return sums[..., 4] / np.maximum(sums[..., 5], 1)
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def _percentile_ci(values: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _resample(
    stat_fn,
    units: np.ndarray,
    n_boot: int,
    seed: int,
    chunk: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(units)
    out = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        out[start : start + c] = stat_fn(idx)
    return out


def bootstrap_ci(
    scores: Sequence[LineScore],
    metric: str = "cer",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
    clusters: Sequence[Hashable] | None = None,
) -> tuple[float, float, float]:
    """(point estimate, lower, upper) for a micro-averaged metric.

    With ``clusters`` (one hashable per score, e.g. the document id) whole clusters
    are resampled instead of single lines.
    """
    if not scores:
        raise ValueError("no scored lines")
    units = _cluster_sum(_array(scores), clusters)
    point = float(_stat(metric, units.sum(axis=0)))
    values = _resample(
        lambda idx: _stat(metric, units[idx].sum(axis=1)), units, n_boot, seed, chunk
    )
    lo, hi = _percentile_ci(values, alpha)
    return point, lo, hi


def paired_bootstrap_diff(
    a: Sequence[LineScore],
    b: Sequence[LineScore],
    metric: str = "cer",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
    clusters: Sequence[Hashable] | None = None,
) -> tuple[float, float, float]:
    """(a - b point difference, lower, upper) resampling the same units for both.

    ``a`` and ``b`` must be the same lines in the same order. For CER/WER a
    negative difference means ``a`` is better; for exact match, positive.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired comparison needs equal, non-empty line lists")
    ua = _cluster_sum(_array(a), clusters)
    ub = _cluster_sum(_array(b), clusters)
    point = float(_stat(metric, ua.sum(axis=0)) - _stat(metric, ub.sum(axis=0)))
    values = _resample(
        lambda idx: (
            _stat(metric, ua[idx].sum(axis=1)) - _stat(metric, ub[idx].sum(axis=1))
        ),
        ua,
        n_boot,
        seed,
        chunk,
    )
    lo, hi = _percentile_ci(values, alpha)
    return point, lo, hi


def _mean_units(
    values: Sequence[float], clusters: Sequence[Hashable] | None
) -> np.ndarray:
    arr = np.column_stack([np.asarray(values, dtype=float), np.ones(len(values))])
    return _cluster_sum(arr, clusters)


def bootstrap_mean(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
    clusters: Sequence[Hashable] | None = None,
) -> tuple[float, float, float]:
    """(mean, lower, upper) of per-item values (e.g. 0/1 exact match), optionally
    resampling whole clusters. The mean is the ratio estimator sum/count."""
    if not len(values):
        raise ValueError("no values")
    units = _mean_units(values, clusters)
    point = float(units[:, 0].sum() / units[:, 1].sum())

    def stat(idx):
        s = units[idx].sum(axis=1)
        return s[..., 0] / np.maximum(s[..., 1], 1)

    lo, hi = _percentile_ci(_resample(stat, units, n_boot, seed, chunk), alpha)
    return point, lo, hi


def paired_bootstrap_mean_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 200,
    clusters: Sequence[Hashable] | None = None,
) -> tuple[float, float, float]:
    """(mean(a) - mean(b), lower, upper) on the same items, same resampled units."""
    if len(a) != len(b) or not len(a):
        raise ValueError("paired comparison needs equal, non-empty value lists")
    ua, ub = _mean_units(a, clusters), _mean_units(b, clusters)
    point = float(ua[:, 0].sum() / ua[:, 1].sum() - ub[:, 0].sum() / ub[:, 1].sum())

    def stat(idx):
        sa, sb = ua[idx].sum(axis=1), ub[idx].sum(axis=1)
        return sa[..., 0] / np.maximum(sa[..., 1], 1) - sb[..., 0] / np.maximum(
            sb[..., 1], 1
        )

    lo, hi = _percentile_ci(_resample(stat, ua, n_boot, seed, chunk), alpha)
    return point, lo, hi


def load_runs(paths: list[Path]) -> dict[str, dict[str, tuple[str, str]]]:
    """{engine: {image: (reference, hypothesis)}} from one or more lines.csv files."""
    runs: dict[str, dict[str, tuple[str, str]]] = {}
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
                if row["image"] in book:
                    raise ValueError(
                        f"duplicate line {row['image']!r} for engine {engine!r}"
                    )
                book[row["image"]] = (row["reference"], row["hypothesis"])
    return runs


def load_columns(
    paths: list[Path], columns: Sequence[str]
) -> dict[str, dict[str, str]]:
    """{column: {image: value}} (first occurrence per image) for extra CSV columns."""
    out: dict[str, dict[str, str]] = {c: {} for c in columns}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path} has no column(s) {missing}")
            for row in reader:
                for c in columns:
                    out[c].setdefault(row["image"], row[c])
    return out


def common_images(runs: dict[str, dict[str, tuple[str, str]]]) -> list[str]:
    """Images present for every engine, in a stable order."""
    sets = [set(book) for book in runs.values()]
    return sorted(set.intersection(*sets)) if sets else []


def scores_by_script(
    runs: dict[str, dict[str, tuple[str, str]]],
    images: list[str],
    view: str,
    ltr: dict[str, str] | None = None,
) -> dict[str, dict[str, list[LineScore | None]]]:
    """{engine: {script or 'all': [LineScore|None aligned to images]}}."""
    out: dict[str, dict[str, list[LineScore | None]]] = {}
    for engine, book in runs.items():
        per_line = [
            score_line(*book[img], view=view, reference_ltr=(ltr or {}).get(img))
            for img in images
        ]
        groups: dict[str, list[LineScore | None]] = {"all": per_line}
        for cls in SCRIPT_CLASSES:
            groups[cls] = [s if (s and s.script == cls) else None for s in per_line]
        out[engine] = groups
    return out


def _pairs(
    xs: list[LineScore | None], clusters: list[Hashable] | None
) -> tuple[list[LineScore], list[Hashable] | None]:
    keep = [i for i, s in enumerate(xs) if s is not None]
    scores = [xs[i] for i in keep]
    return scores, ([clusters[i] for i in keep] if clusters is not None else None)


def summarise(
    paths: list[Path],
    view: str = "ordered",
    n_boot: int = 2000,
    seed: int = 0,
    baseline: str | None = None,
    min_lines: int = 30,
    cluster_by: str | None = None,
    use_ltr: bool = False,
) -> dict:
    """Intervals per engine and script class, plus paired differences to a baseline."""
    runs = load_runs(paths)
    images = common_images(runs)
    if not images:
        raise ValueError("no images are shared by every engine")
    extra = ([cluster_by] if cluster_by else []) + (
        ["reference_ltr"] if use_ltr else []
    )
    cols = load_columns(paths, extra) if extra else {}
    clusters = [cols[cluster_by][img] for img in images] if cluster_by else None
    ltr = cols.get("reference_ltr") if use_ltr else None
    dropped = {
        e: len(b) - len(images) for e, b in runs.items() if len(b) != len(images)
    }
    scored = scores_by_script(runs, images, view, ltr)
    result: dict = {
        "view": view,
        "n_boot": n_boot,
        "seed": seed,
        "images": len(images),
        "cluster_by": cluster_by,
        "clusters": len(set(clusters)) if clusters else None,
        "use_ltr": use_ltr,
        "dropped_unshared": dropped,
        "min_lines": min_lines,
        "intervals": [],
        "differences": [],
    }
    for engine, groups in scored.items():
        for script, xs in groups.items():
            lines, cl = _pairs(xs, clusters)
            if len(lines) < min_lines:
                continue
            row = {"engine": engine, "script": script, "lines": len(lines)}
            for metric in METRICS:
                p, lo, hi = bootstrap_ci(lines, metric, n_boot, seed, clusters=cl)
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
                cl = [clusters[i] for i in keep] if clusters is not None else None
                row = {"engine": engine, "baseline": baseline, "script": script}
                row["lines"] = len(keep)
                for metric in METRICS:
                    p, lo, hi = paired_bootstrap_diff(
                        a, b, metric, n_boot, seed, clusters=cl
                    )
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
    unit = (
        f"resampling {result['clusters']} {result['cluster_by']} clusters"
        if result.get("cluster_by")
        else "resampling lines"
    )
    out = [
        f"view={result['view']}  lines shared by all engines={result['images']}  "
        f"bootstrap={result['n_boot']}x (95% percentile interval, {unit})"
    ]
    if result.get("use_ltr"):
        out.append("ordered view also accepts the visual left-to-right reference")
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
        "--cluster-by", default=None, help="CSV column to resample, e.g. doc_id"
    )
    ap.add_argument(
        "--use-ltr", action="store_true", help="accept reference_ltr in 'ordered'"
    )
    ap.add_argument(
        "--json", type=Path, default=None, help="also write results as JSON"
    )
    args = ap.parse_args(argv)
    result = summarise(
        args.csv,
        args.view,
        args.n_boot,
        args.seed,
        args.baseline,
        args.min_lines,
        args.cluster_by,
        args.use_ltr,
    )
    print(format_summary(result))
    if args.json:
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
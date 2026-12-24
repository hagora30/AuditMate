from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from auditmate import field_postprocess
from auditmate.ocr_stats import bootstrap_mean, paired_bootstrap_mean_diff

ROUTER = "router"
TEST_SPLIT = "test_seen"
# Files that define how Gate A results are produced and scored. Only these are bound to the
# frozen commit, so later work (Gate B training tools, other adapters) does not invalidate it.
FROZEN_PATHS: tuple[str, ...] = (
    "src/auditmate/field_canon.py",
    "src/auditmate/field_postprocess.py",
    "src/auditmate/gate_a.py",
    "src/auditmate/ocr_engines.py",
    "src/auditmate/ocr_metrics.py",
    "src/auditmate/ocr_stats.py",
    "src/auditmate/postprocess_eval.py",
    "src/auditmate/synth_field_eval.py",
    "src/auditmate/synth_ocr_eval.py",
    "tests/test_field_canon.py",
    "tests/test_field_postprocess.py",
    "tests/test_gate_a.py",
    "tests/test_ocr_engines.py",
    "tests/test_ocr_metrics.py",
    "tests/test_ocr_stats.py",
    "tests/test_postprocess_eval.py",
    "tests/test_synth_field_eval.py",
    "tests/test_synth_ocr_eval.py",
)
STATUS = ("pass", "fail", "pending", "reference", "n/a")


class FrozenError(RuntimeError):
    """The configuration is missing, changed or no longer matches the source tree."""


@dataclass(frozen=True)
class Criteria:
    primary_kinds: tuple[str, ...] = ("amount", "id", "date")
    secondary_kinds: tuple[str, ...] = ("name", "currency")
    primary_tie_margin: float = 0.02
    metric: str = "canonical_exact_pp"
    max_mean_latency_ms: float = 500.0
    max_empty_rate: float = 0.05
    max_failed_fields: int = 0
    n_boot: int = 2000
    alpha: float = 0.05
    seed: int = 0
    cluster_by: str = "doc_id"
    min_items: int = 30
    test_split: str = TEST_SPLIT


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError as exc:
        raise FrozenError("git is not available, so the freeze cannot be verified") from exc


def _tree_problems(repo: Path, commit: str, paths: list[str] | tuple[str, ...]) -> list[str]:
    """Why the frozen ``paths`` do not match ``commit`` (empty list = they match)."""
    problems = []
    if _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").returncode != 0:
        return [f"commit {commit} not found"]
    if _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        problems.append(f"HEAD does not descend from frozen commit {commit[:10]}")
    if _git(repo, "status", "--porcelain", "--", *paths).stdout.strip():
        problems.append("uncommitted or untracked changes in the frozen files")
    if _git(repo, "diff", "--quiet", commit, "--", *paths).returncode != 0:
        problems.append(f"frozen files differ from frozen commit {commit[:10]}")
    return problems


def _postprocess_sha() -> str:
    return _sha256(Path(field_postprocess.__file__))


def verify_frozen(config_path: Path | None, repo: Path | None = None, allow_dirty: bool = False):
    """Return the config if it is frozen and the source still matches; else raise."""
    if config_path is None:
        raise FrozenError("test_seen runs need --frozen-config <gate_a_config.json>")
    if not config_path.exists():
        raise FrozenError(f"frozen config {config_path} does not exist")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not config.get("frozen"):
        raise FrozenError("config is not marked frozen")
    pp = config.get("postprocess", {})
    if pp.get("rule_version") != field_postprocess.RULE_VERSION:
        raise FrozenError("post-processing rule version changed since the freeze")
    if pp.get("sha256") != _postprocess_sha():
        raise FrozenError("field_postprocess.py changed since the freeze")
    if not allow_dirty:
        root = repo or Path.cwd()
        problems = _tree_problems(root, config["git_commit"], config["frozen_paths"])
        for rel, digest in config.get("frozen_sha256", {}).items():
            path = root / rel
            if not path.exists() or _sha256(path) != digest:
                problems.append(f"{rel} changed since the freeze")
        if problems:
            raise FrozenError("; ".join(problems))
    return config


def require_frozen(config_path: Path | None, repo: Path | None = None) -> dict:
    """Guard for any ``test_seen`` run: raises :class:`FrozenError` unless frozen."""
    return verify_frozen(config_path, repo)


def load_rows(paths: list[Path], metric: str) -> dict[str, dict[str, dict]]:
    """{engine: {field key: row}} from fields CSVs that carry ``metric``."""
    runs: dict[str, dict[str, dict]] = {}
    owner: dict[str, Path] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if metric not in (reader.fieldnames or []):
                raise ValueError(f"{path} has no column {metric!r} (run postprocess_eval first?)")
            for row in reader:
                engine = row["engine"]
                if engine in owner and owner[engine] != path:
                    raise ValueError(
                        f"engine {engine!r} appears in both {owner[engine]} and {path}"
                    )
                owner[engine] = path
                runs.setdefault(engine, {})[row["key"]] = row
    return runs


def hardware_label(runs: dict[str, dict[str, dict]]) -> str:
    """The single hardware label of the rows (``cpu`` when the column is absent)."""
    labels = {r.get("hardware") or "cpu" for book in runs.values() for r in book.values()}
    if len(labels) != 1:
        raise ValueError(
            f"rows mix hardware labels {sorted(labels)}; evaluate one device at a time"
        )
    return labels.pop()


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _kind_mean(book: dict[str, dict], keys: list[str], kinds: tuple[str, ...], metric: str):
    vals = [float(book[k][metric]) for k in keys if book[k]["kind"] in kinds]
    return _mean(vals), len(vals)


def search_router(
    runs: dict[str, dict[str, dict]], criteria: Criteria, hardware: str = "cpu", top: int = 5
) -> dict:
    """Test every engine-to-kind assignment; return the best feasible router and a report.

    Accuracy and latency come from the rows (development split). Feasible means the mean
    latency over all fields is within ``criteria.max_mean_latency_ms`` (CPU only; on other
    hardware every assignment is feasible and the latency is reported, not constrained).
    Selection: among feasible assignments whose primary accuracy is within
    ``primary_tie_margin`` of the best, order by the secondary kinds in turn, then primary
    accuracy, then mean latency, then the assignment itself (deterministic).
    """
    keys = sorted(set.intersection(*[set(b) for b in runs.values()]))
    engines = sorted(runs)
    first = runs[engines[0]]
    kinds = sorted({first[k]["kind"] for k in keys})
    stats: dict[tuple[str, str], tuple[float, float, int]] = {}
    for e in engines:
        for kind in kinds:
            ks = [k for k in keys if first[k]["kind"] == kind]
            stats[(e, kind)] = (
                sum(float(runs[e][k][criteria.metric]) for k in ks),
                sum(float(runs[e][k]["seconds"]) for k in ks),
                len(ks),
            )
    total = len(keys)
    primary_n = sum(stats[(engines[0], k)][2] for k in kinds if k in criteria.primary_kinds)
    budget = criteria.max_mean_latency_ms
    rows = []
    for combo in itertools.product(engines, repeat=len(kinds)):
        assign = dict(zip(kinds, combo, strict=True))
        primary = sum(stats[(assign[k], k)][0] for k in kinds if k in criteria.primary_kinds)
        secondary = [
            stats[(assign[k], k)][0] / stats[(assign[k], k)][2]
            for k in criteria.secondary_kinds
            if k in assign
        ]
        mean_ms = 1000 * sum(stats[(assign[k], k)][1] for k in kinds) / total
        rows.append(
            {
                "assignment": assign,
                "primary": primary / primary_n if primary_n else float("nan"),
                "secondary": secondary,
                "mean_ms": mean_ms,
                "feasible": hardware != "cpu" or mean_ms <= budget,
            }
        )
    feasible = [r for r in rows if r["feasible"]]
    if not feasible:
        fastest = min(r["mean_ms"] for r in rows)
        raise ValueError(
            f"no engine combination meets the {budget:.0f} ms budget "
            f"(fastest possible: {fastest:.0f} ms)"
        )
    best = max(r["primary"] for r in feasible)
    tied = [r for r in feasible if r["primary"] >= best - criteria.primary_tie_margin]

    def order(r):
        return (
            [-v for v in r["secondary"]],
            -r["primary"],
            r["mean_ms"],
            tuple(r["assignment"].items()),
        )

    ranked = sorted(tied, key=order)
    chosen = ranked[0]
    return {
        "router": chosen["assignment"],
        "combinations_tested": len(rows),
        "feasible": len(feasible),
        "tied_on_primary": len(tied),
        "best_feasible_primary": best,
        "budget_ms": budget if hardware == "cpu" else None,
        "hardware": hardware,
        "kinds": kinds,
        "engines": engines,
        "top": [
            {k: r[k] for k in ("assignment", "primary", "secondary", "mean_ms")}
            for r in ranked[:top]
        ],
    }


def _check_coverage(runs: dict[str, dict[str, dict]], allow_partial: bool = False) -> None:
    """Every engine must have run on the same fields, or the intersection silently shrinks."""
    union = set().union(*[set(b) for b in runs.values()])
    short = {e: len(union) - len(b) for e, b in runs.items() if len(b) != len(union)}
    if short and not allow_partial:
        raise ValueError(
            f"engines cover different fields (missing counts: {short}); run every engine on "
            "the same documents before freezing or evaluating"
        )


def select_baseline(runs: dict[str, dict[str, dict]], criteria: Criteria) -> str:
    """Best single engine on the primary metric (kinds in ``criteria.primary_kinds``)."""
    keys = sorted(set.intersection(*[set(b) for b in runs.values()]))
    best = []
    for engine, book in runs.items():
        acc, _ = _kind_mean(book, keys, criteria.primary_kinds, criteria.metric)
        best.append((-acc, engine))
    return sorted(best)[0][1]


def freeze(
    dev_paths: list[Path],
    out_path: Path,
    criteria: Criteria | None = None,
    repo: Path | None = None,
    allow_dirty: bool = False,
    attestations: dict | None = None,
    paths: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """Pick the router and baseline on development rows and write the frozen config."""
    criteria = criteria or Criteria()
    repo = repo or Path.cwd()
    runs = load_rows(dev_paths, criteria.metric)
    splits = {r["split"] for book in runs.values() for r in book.values()}
    if criteria.test_split in splits:
        raise ValueError("development rows must not contain the test split")
    _check_coverage(runs)
    hardware = hardware_label(runs)
    search = search_router(runs, criteria, hardware)
    head = _git(repo, "rev-parse", "HEAD")
    commit = head.stdout.strip()
    if head.returncode != 0 and not allow_dirty:
        raise FrozenError("not a git repository: cannot record the frozen commit")
    frozen_paths = [p for p in (paths or FROZEN_PATHS) if (repo / p).exists()]
    if not frozen_paths:
        raise FrozenError(f"none of the files to freeze exist under {repo}")
    if not allow_dirty:
        problems = _tree_problems(repo, commit, frozen_paths)
        if problems:
            raise FrozenError("commit your changes before freezing: " + "; ".join(problems))
    engines = sorted(runs)
    unknown = set(attestations or {}) - set(engines)
    if unknown:
        raise ValueError(f"attestations for unknown engines: {sorted(unknown)}")
    config = {
        "frozen": True,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "criteria": asdict(criteria),
        "hardware": hardware,
        "baseline": select_baseline(runs, criteria),
        "router": search["router"],
        "router_search": search,
        "dev_fields": len(next(iter(runs.values()))),
        "postprocess": {
            "rule_version": field_postprocess.RULE_VERSION,
            "sha256": _postprocess_sha(),
        },
        "frozen_paths": frozen_paths,
        "frozen_sha256": {p: _sha256(repo / p) for p in frozen_paths},
        "dev_inputs": [{"path": str(p), "sha256": _sha256(p)} for p in dev_paths],
        "attestations": {
            e: {"licence": None, "windows_install": None, **(attestations or {}).get(e, {})}
            for e in engines
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def _candidate_rows(name: str, runs, router: dict[str, str], keys: list[str]) -> list[dict]:
    if name == ROUTER:
        first = next(iter(runs.values()))
        return [runs[router[first[k]["kind"]]][k] for k in keys]
    return [runs[name][k] for k in keys]


def _p95(values: list[float]) -> float:
    return float(np.percentile(values, 95)) if values else float("nan")


def _latency(rows: list[dict]) -> dict:
    secs = [float(r["seconds"]) for r in rows]
    by_kind: dict[str, list[float]] = defaultdict(list)
    by_doc: dict[str, float] = defaultdict(float)
    for r, s in zip(rows, secs, strict=True):
        by_kind[r["kind"]].append(s)
        by_doc[r["doc_id"]] += s
    docs = list(by_doc.values())
    return {
        "mean_ms_per_field": 1000 * _mean(secs),
        "p95_ms_per_field": 1000 * _p95(secs),
        "per_kind_mean_ms": {k: 1000 * _mean(v) for k, v in sorted(by_kind.items())},
        "mean_ms_per_document": 1000 * _mean(docs),
        "p95_ms_per_document": 1000 * _p95(docs),
        "max_ms_per_document": 1000 * max(docs) if docs else float("nan"),
        "documents": len(docs),
    }


def _attestation(engines: set[str], attestations: dict) -> str:
    states = []
    for e in engines:
        a = attestations.get(e, {})
        states += [a.get("licence"), a.get("windows_install")]
    if any(s is False for s in states):
        return "fail"
    return "pass" if all(s is True for s in states) else "pending"


def evaluate(
    config: dict,
    test_paths: list[Path],
    dev_dry_run: bool = False,
) -> dict:
    """Evaluate every candidate against the frozen baseline on ``test_paths`` rows."""
    c = Criteria(**{**asdict(Criteria()), **config["criteria"]})
    c = Criteria(
        **{
            **asdict(c),
            "primary_kinds": tuple(c.primary_kinds),
            "secondary_kinds": tuple(c.secondary_kinds),
        }
    )
    runs = load_rows(test_paths, c.metric)
    hardware = hardware_label(runs)
    if hardware != config.get("hardware", "cpu"):
        raise ValueError(
            f"rows are labelled hardware={hardware!r} but the config was frozen for "
            f"{config.get('hardware', 'cpu')!r}; CPU and GPU runs are evaluated separately"
        )
    _check_coverage(runs, allow_partial=dev_dry_run)
    splits = {r["split"] for book in runs.values() for r in book.values()}
    if dev_dry_run and c.test_split in splits:
        raise ValueError("--dev-dry-run is for development rows, not the test split")
    if not dev_dry_run and splits != {c.test_split}:
        raise ValueError(f"evaluation needs rows from split {c.test_split!r}, got {sorted(splits)}")
    needed = {config["baseline"], *config["router"].values()}
    missing = needed - set(runs)
    if missing:
        raise ValueError(f"missing engines in the evaluation rows: {sorted(missing)}")
    keys = sorted(set.intersection(*[set(b) for b in runs.values()]))
    router = config["router"]
    names = [*sorted(runs), ROUTER]
    if len(set(router.values())) == 1:
        names.remove(ROUTER)  # identical to a single engine
    baseline_rows = _candidate_rows(config["baseline"], runs, router, keys)

    def primary(rows):
        idx = [i for i, r in enumerate(rows) if r["kind"] in c.primary_kinds]
        return idx

    pidx = primary(baseline_rows)
    clusters_all = [baseline_rows[i][c.cluster_by] for i in pidx]
    report: dict = {
        "criteria": asdict(c),
        "hardware": hardware,
        "baseline": config["baseline"],
        "router": router,
        "fields": len(keys),
        "primary_fields": len(pidx),
        "candidates": [],
    }
    for name in names:
        rows = _candidate_rows(name, runs, router, keys)
        vals = [float(rows[i][c.metric]) for i in pidx]
        base_vals = [float(baseline_rows[i][c.metric]) for i in pidx]
        primary_point, primary_lo, primary_hi = bootstrap_mean(
            vals, c.n_boot, c.seed, c.alpha, clusters=clusters_all
        )
        checks = []
        is_base = name == config["baseline"]
        if is_base:
            sup = {"id": "superiority", "status": "reference", "value": None}
        else:
            d, dlo, dhi = paired_bootstrap_mean_diff(
                vals, base_vals, c.n_boot, c.seed, c.alpha, clusters=clusters_all
            )
            sup = {
                "id": "superiority",
                "status": "pass" if dlo > 0 else "fail",
                "value": {"diff": d, "lo": dlo, "hi": dhi},
            }
        checks.append(sup)
        worst = []
        for kind in c.primary_kinds:
            sel = [j for j, i in enumerate(pidx) if rows[i]["kind"] == kind]
            if len(sel) < c.min_items:
                continue
            a = [vals[j] for j in sel]
            b = [base_vals[j] for j in sel]
            cl = [clusters_all[j] for j in sel]
            d, dlo, dhi = paired_bootstrap_mean_diff(a, b, c.n_boot, c.seed, c.alpha, clusters=cl)
            worst.append({"kind": kind, "diff": d, "lo": dlo, "hi": dhi, "ok": dhi >= 0})
        checks.append(
            {
                "id": "no_regression_kinds",
                "status": "pass" if all(w["ok"] for w in worst) else "fail",
                "value": worst,
            }
        )
        sev = [j for j, i in enumerate(pidx) if rows[i]["level"] == "severe"]
        if len(sev) >= c.min_items:
            d, dlo, dhi = paired_bootstrap_mean_diff(
                [vals[j] for j in sev],
                [base_vals[j] for j in sev],
                c.n_boot,
                c.seed,
                c.alpha,
                clusters=[clusters_all[j] for j in sev],
            )
            checks.append(
                {
                    "id": "no_regression_severe",
                    "status": "pass" if dhi >= 0 else "fail",
                    "value": {"diff": d, "lo": dlo, "hi": dhi, "items": len(sev)},
                }
            )
        else:
            checks.append({"id": "no_regression_severe", "status": "n/a", "value": len(sev)})
        lat = _latency(rows)
        if hardware == "cpu":
            latency_status = "pass" if lat["mean_ms_per_field"] <= c.max_mean_latency_ms else "fail"
        else:
            latency_status = "n/a"  # the budget is defined on CPU; other devices are not comparable
        checks.append(
            {
                "id": "latency",
                "status": latency_status,
                "value": lat["mean_ms_per_field"],
                "threshold": c.max_mean_latency_ms,
            }
        )
        empty = sum(1 for r in rows if not r["hypothesis"].strip()) / len(rows)
        failed = sum(1 for r in rows if r["error"])
        checks.append(
            {
                "id": "empty_rate",
                "status": "pass" if empty <= c.max_empty_rate else "fail",
                "value": empty,
                "threshold": c.max_empty_rate,
            }
        )
        checks.append(
            {
                "id": "failed_fields",
                "status": "pass" if failed <= c.max_failed_fields else "fail",
                "value": failed,
            }
        )
        used = {r["engine"] for r in rows}
        checks.append(
            {
                "id": "attestation",
                "status": _attestation(used, config.get("attestations", {})),
                "value": sorted(used),
            }
        )
        secondary = {}
        for kind in c.secondary_kinds:
            sel = [i for i, r in enumerate(rows) if r["kind"] == kind]
            if len(sel) < c.min_items:
                continue
            a = [float(rows[i][c.metric]) for i in sel]
            b = [float(baseline_rows[i][c.metric]) for i in sel]
            cl = [rows[i][c.cluster_by] for i in sel]
            point, lo, hi = bootstrap_mean(a, c.n_boot, c.seed, c.alpha, clusters=cl)
            entry = {"items": len(sel), "point": point, "lo": lo, "hi": hi}
            if not is_base:
                d, dlo, dhi = paired_bootstrap_mean_diff(
                    a, b, c.n_boot, c.seed, c.alpha, clusters=cl
                )
                entry["vs_baseline"] = {"diff": d, "lo": dlo, "hi": dhi}
            secondary[kind] = entry
        statuses = [k["status"] for k in checks]
        eligible = "fail" not in statuses and "pending" not in statuses
        report["candidates"].append(
            {
                "name": name,
                "engines_used": sorted(used),
                "primary": {
                    "point": primary_point,
                    "lo": primary_lo,
                    "hi": primary_hi,
                    "items": len(vals),
                },
                "latency": lat,
                "checks": checks,
                "secondary": secondary,
                "eligible": eligible,
                "provisional": "fail" not in statuses and "pending" in statuses,
                "is_baseline": is_base,
            }
        )
    report["decision"] = _decide(report["candidates"], config["baseline"])
    return report


def _decide(candidates: list[dict], baseline: str) -> dict:
    def ok(c):
        return c["eligible"] or c["provisional"]

    improvers = [
        c
        for c in candidates
        if not c["is_baseline"]
        and ok(c)
        and next(k for k in c["checks"] if k["id"] == "superiority")["status"] == "pass"
    ]
    base = next(c for c in candidates if c["is_baseline"])
    if improvers:
        best = max(improvers, key=lambda c: c["primary"]["point"])
        why = "significantly better than the baseline and within every constraint"
        chosen = best
    elif ok(base):
        chosen, why = base, "no candidate significantly improves on the baseline; keep the baseline"
    else:
        return {
            "selected": None,
            "status": "none",
            "reason": "no candidate satisfies all gating criteria",
        }
    return {
        "selected": chosen["name"],
        "status": "provisional" if chosen["provisional"] else "selected",
        "reason": why + ("; attestations still pending" if chosen["provisional"] else ""),
    }


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def format_report(report: dict) -> str:
    sec_kinds = list(report["criteria"].get("secondary_kinds", ()))
    out = [
        f"baseline={report['baseline']}  hardware={report.get('hardware', 'cpu')}  "
        f"fields={report['fields']}  primary fields={report['primary_fields']}",
        f"router: {report['router']}",
        "(secondary kinds are reported and break ties; they never gate a candidate)",
        "",
        f"{'candidate':<40}{'primary [95% CI]':<24}"
        + "".join(f"{k:>10}" for k in sec_kinds)
        + f"{'ms/field':>10}{'ms/doc':>9}  elig",
    ]
    for c in report["candidates"]:
        p = c["primary"]
        elig = "yes" if c["eligible"] else ("prov" if c["provisional"] else "no")
        sec = "".join(
            f"{_pct(c['secondary'][k]['point']) if k in c['secondary'] else '  n/a':>10}"
            for k in sec_kinds
        )
        out.append(
            f"{c['name']:<40}{_pct(p['point'])} [{_pct(p['lo'])},{_pct(p['hi'])}]  {sec}"
            f"{c['latency']['mean_ms_per_field']:>10.0f}"
            f"{c['latency']['mean_ms_per_document']:>9.0f}  {elig}"
        )
        for k in c["checks"]:
            if k["status"] not in ("pass", "reference"):
                out.append(f"    - {k['id']}: {k['status']}")
    d = report["decision"]
    out += ["", f"decision: {d['status']} -> {d.get('selected')}  ({d['reason']})"]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    description = (__doc__ or "Gate A evaluation and router selection.").split("\n", 1)[0]
    ap = argparse.ArgumentParser(prog="auditmate.gate_a", description=description)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fz = sub.add_parser("freeze", help="pick router and baseline on development rows")
    fz.add_argument("csv", nargs="+", type=Path, help="fields_pp.csv of the development split")
    fz.add_argument("--out", type=Path, required=True)
    fz.add_argument("--allow-dirty", action="store_true", help="tests only")
    fz.add_argument(
        "--attestations",
        type=Path,
        default=None,
        help='JSON {"engine": {"licence": true, "windows_install": true}} recorded in the config',
    )
    fz.add_argument(
        "--paths", nargs="+", default=None, help="files to bind to the freeze (default: Gate A set)"
    )
    ev = sub.add_parser("evaluate", help="evaluate candidates on frozen config")
    ev.add_argument("csv", nargs="+", type=Path, help="fields_pp.csv of the test split")
    ev.add_argument("--config", type=Path, required=True)
    ev.add_argument("--out", type=Path, default=None)
    ev.add_argument("--dev-dry-run", action="store_true", help="rehearse on development rows")
    ev.add_argument("--allow-dirty", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        attested = (
            json.loads(args.attestations.read_text(encoding="utf-8")) if args.attestations else None
        )
        config = freeze(
            args.csv,
            args.out,
            allow_dirty=args.allow_dirty,
            attestations=attested,
            paths=args.paths,
        )
        search = config["router_search"]
        print(
            json.dumps(
                {
                    **{k: config[k] for k in ("baseline", "router", "hardware", "git_commit")},
                    "combinations_tested": search["combinations_tested"],
                    "feasible": search["feasible"],
                    "tied_on_primary": search["tied_on_primary"],
                },
                indent=2,
            )
        )
        return 0
    config = verify_frozen(args.config, allow_dirty=args.allow_dirty)
    report = evaluate(config, args.csv, dev_dry_run=args.dev_dry_run)
    print(format_report(report))
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

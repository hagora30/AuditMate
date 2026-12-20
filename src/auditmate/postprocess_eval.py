from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from auditmate.field_canon import canonical_match, kind_of
from auditmate.field_postprocess import RULE_VERSION, RULES, postprocess_field

RULE_KINDS = {
    "amount_group_reversal": ("amount",),
    "amount_separator": ("amount",),
    "id_spacing": ("id",),
    "id_lookalike": ("id",),
    "currency_lexicon": ("currency",),
}
PP_COLUMNS = [
    "pp_hypothesis",
    "pp_rules",
    "pp_status",
    "pp_review_reason",
    "canonical_exact_pp",
    "canonical_reordered_pp",
]


def _correct(row: dict, text: str) -> bool:
    return canonical_match(row["field"], text, row["value"], row["surface"])[0]


def process_rows(rows: list[dict]) -> list[dict]:
    """Add the post-processed columns to every row (raw columns untouched)."""
    out = []
    for row in rows:
        result = postprocess_field(row["field"], row["hypothesis"])
        strict, reordered = canonical_match(
            row["field"], result.corrected, row["value"], row["surface"]
        )
        out.append(
            {
                **row,
                "pp_hypothesis": result.corrected,
                "pp_rules": "|".join(result.rules),
                "pp_status": result.status,
                "pp_review_reason": result.review_reason,
                "canonical_exact_pp": int(strict),
                "canonical_reordered_pp": int(reordered),
            }
        )
    return out


def rule_report(rows: list[dict]) -> list[dict]:
    """Precision, recall and net effect of every rule, per engine, in isolation."""
    engines = sorted({r["engine"] for r in rows})
    report = []
    for engine in engines:
        mine = [r for r in rows if r["engine"] == engine]
        for rule in RULES:
            kinds = RULE_KINDS[rule]
            scope = [r for r in mine if kind_of(r["field"]) in kinds]
            if not scope:
                continue
            applied = fixes = harms = neutral = failures = 0
            for r in scope:
                raw_ok = _correct(r, r["hypothesis"])
                failures += not raw_ok
                res = postprocess_field(r["field"], r["hypothesis"], {rule})
                if res.corrected == r["hypothesis"]:
                    continue
                applied += 1
                new_ok = _correct(r, res.corrected)
                if new_ok and not raw_ok:
                    fixes += 1
                elif raw_ok and not new_ok:
                    harms += 1
                else:
                    neutral += 1
            report.append(
                {
                    "engine": engine,
                    "rule": rule,
                    "kinds": list(kinds),
                    "scope_items": len(scope),
                    "scope_failures": failures,
                    "applied": applied,
                    "fixes": fixes,
                    "harms": harms,
                    "neutral": neutral,
                    "precision": fixes / applied if applied else None,
                    "precision_effective": (fixes / (fixes + harms) if fixes + harms else None),
                    "recall": fixes / failures if failures else None,
                    "net_points": 100 * (fixes - harms) / len(scope),
                }
            )
    return report


def kind_report(processed: list[dict]) -> list[dict]:
    """Raw vs post-processed accuracy and the review-fallback statistics."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in processed:
        groups[(r["engine"], kind_of(r["field"]))].append(r)
        groups[(r["engine"], "all")].append(r)
    out = []
    for (engine, kind), rs in sorted(groups.items()):
        n = len(rs)
        raw_ok = [r["canonical_exact"] == "1" for r in rs]
        pp_ok = [int(r["canonical_exact_pp"]) == 1 for r in rs]
        flagged = [r["pp_status"] == "needs_review" for r in rs]
        accepted = [i for i in range(n) if not flagged[i]]
        wrong_flagged = sum(1 for i in range(n) if not pp_ok[i] and flagged[i])
        wrong_silent = sum(1 for i in range(n) if not pp_ok[i] and not flagged[i])
        out.append(
            {
                "engine": engine,
                "kind": kind,
                "items": n,
                "raw_exact": sum(raw_ok) / n,
                "pp_exact": sum(pp_ok) / n,
                "delta_points": 100 * (sum(pp_ok) - sum(raw_ok)) / n,
                "flagged_for_review": sum(flagged),
                "wrong_flagged": wrong_flagged,
                "wrong_unflagged": wrong_silent,
                "review_precision": wrong_flagged / sum(flagged) if sum(flagged) else None,
                "review_recall": (
                    wrong_flagged / (wrong_flagged + wrong_silent)
                    if wrong_flagged + wrong_silent
                    else None
                ),
                "auto_accept_coverage": len(accepted) / n,
                "auto_accept_accuracy": (
                    sum(pp_ok[i] for i in accepted) / len(accepted) if accepted else None
                ),
            }
        )
    return out


def evaluate(paths: list[Path], out_dir: Path) -> dict:
    rows: list[dict] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows.extend(csv.DictReader(fh))
    if not rows:
        raise ValueError("no field rows to post-process")
    processed = process_rows(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [*rows[0].keys(), *PP_COLUMNS]
    with (out_dir / "fields_pp.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(processed)
    report = {
        "rule_version": RULE_VERSION,
        "inputs": [str(p) for p in paths],
        "rows": len(rows),
        "rules": rule_report(rows),
        "kinds": kind_report(processed),
    }
    (out_dir / "pp_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def format_report(report: dict) -> str:
    width = max([len(r["engine"]) for r in report["rules"]] + [6]) + 2
    out = [f"post-processing rule version {report['rule_version']}  rows={report['rows']}"]
    out += ["", "per rule, in isolation (precision = fixes/applied)"]
    out.append(
        f"{'engine':<{width}}{'rule':<24}{'applied':>8}{'fixes':>7}{'harms':>7}"
        f"{'neutral':>8}{'prec':>7}{'eff.prec':>9}{'recall':>8}{'net pts':>9}"
    )
    for r in report["rules"]:
        out.append(
            f"{r['engine']:<{width}}{r['rule']:<24}{r['applied']:>8}{r['fixes']:>7}"
            f"{r['harms']:>7}{r['neutral']:>8}{_pct(r['precision']):>7}"
            f"{_pct(r['precision_effective']):>9}{_pct(r['recall']):>8}"
            f"{r['net_points']:>9.2f}"
        )
    out += ["", "per field kind, all rules plus the review fallback"]
    out.append(
        f"{'engine':<{width}}{'kind':<10}{'n':>6}{'raw':>7}{'pp':>7}{'delta':>7}"
        f"{'flagged':>8}{'silent':>7}{'rev.rec':>8}{'cover':>7}{'acc|auto':>9}"
    )
    for r in report["kinds"]:
        out.append(
            f"{r['engine']:<{width}}{r['kind']:<10}{r['items']:>6}"
            f"{_pct(r['raw_exact']):>7}{_pct(r['pp_exact']):>7}"
            f"{r['delta_points']:>7.1f}{r['flagged_for_review']:>8}"
            f"{r['wrong_unflagged']:>7}{_pct(r['review_recall']):>8}"
            f"{_pct(r['auto_accept_coverage']):>7}{_pct(r['auto_accept_accuracy']):>9}"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="auditmate.postprocess_eval",
        description="Evaluate field post-processing rules on fields.csv runs.",
    )
    ap.add_argument("csv", nargs="+", type=Path, help="fields.csv file(s)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    print(format_report(evaluate(args.csv, args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

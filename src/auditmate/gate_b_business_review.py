"""Score and calibrate the hybrid on saved development predictions only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from auditmate.gate_b_hybrid_review import evidence_for, flag, load
from auditmate.gate_b_multiocr_compare import review_stats
from auditmate.gate_b_signals import date_value
from auditmate.generator.surface import CURRENCY_AR, CURRENCY_EN
from auditmate.ocr_metrics import fold_text
from auditmate.text_norm import date_candidates


def unambiguous_date(text: str):
    """Return a date only if the surface admits exactly one interpretation."""
    candidates = date_candidates(text)
    return next(iter(candidates)) if len(candidates) == 1 else None


def currency_value(text: str) -> str | None:
    """Resolve complete known aliases; standalone ambiguous symbols need review."""
    value = fold_text(text).upper()
    if value in CURRENCY_EN or value in CURRENCY_AR:
        return value
    matches = {
        code
        for lexicon in (CURRENCY_EN, CURRENCY_AR)
        for code, aliases in lexicon.items()
        for alias in aliases
        if fold_text(alias).upper() == value and value not in {"$", "£", "€"}
    }
    return next(iter(matches)) if len(matches) == 1 else None


def business_equal(row: dict) -> bool:
    label, pred = row["label"], row["prediction"]
    if row["kind"] == "date":
        # The generator emits DMY, YMD or textual dates, never MDY. Its label
        # follows that documented contract; predictions must be unambiguous.
        a, b = date_value(label), unambiguous_date(pred)
        return a is not None and b is not None and a == b.isoformat()
    if row["kind"] == "currency":
        a, b = currency_value(label), currency_value(pred)
        return a is not None and a == b
    return not int(row["wrong"])


def run(root: Path, names: Path, candidate: Path, review: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    rows = load(root, names, candidate, review)
    evidence = evidence_for(rows)
    surface_wrong = {r["key"]: r["wrong"] for r in rows}
    for r in rows:
        r["wrong"] = int(not business_equal(r))
    fixed = {}
    for r in rows:
        fixed[r["key"]] = [
            f for f in r["flags"].split("|") if f and f != "low_or_invalid_confidence"
        ]

    def decide(r: dict, choice: tuple) -> list[str]:
        kind = r["kind"]
        base = fixed[r["key"]]
        threshold, mode = choice
        flags = flag(r, evidence[r["key"]], base, {kind: (threshold, mode)})
        if kind == "date" and unambiguous_date(r["prediction"]) is None:
            flags.append("invalid_canonical_date")
        if kind == "currency" and currency_value(r["prediction"]) is None:
            flags.append("unknown_or_ambiguous_currency")
        return sorted(set(flags))

    options = {
        "name": [
            (t, m) for t in (0, 0.9, 0.95, 0.98, 0.995) for m in ("none", "support", "conflict")
        ],
        "date": [(t, m) for t in (0.8, 0.9, 0.95, 0.98, 0.995) for m in ("none", "checks")],
        "id": [(t, m) for t in (0.8, 0.9, 0.95, 0.98, 0.995) for m in ("format", "checks")],
        "currency": [(t, "none") for t in (0, 0.8, 0.9, 0.95, 0.98, 0.995)],
    }

    # Other fields retain the original diagnostic baseline decisions.
    def baseline_flag(r: dict) -> bool:
        if r["kind"] == "name":
            score = r["confidence"]
            return not math.isfinite(score) or not 0.95 <= score <= 1 or not r["prediction"].strip()
        return r["baseline_review"]

    cal = [r for r in rows if r["partition"] == "calibration"]
    check = [r for r in rows if r["partition"] == "check"]
    if not cal or not check:
        raise ValueError("empty development partition")
    untouched = [r for r in cal if r["kind"] not in options]
    initial = review_stats(untouched, {r["key"]: baseline_flag(r) for r in untouched})
    states = {initial["reviewed"]: (initial["false_accepts"], {})}
    budget = len(cal) // 5
    for kind, choices in options.items():
        group = [r for r in cal if r["kind"] == kind]
        updated = {}
        for choice in choices:
            stats = review_stats(group, {r["key"]: bool(decide(r, choice)) for r in group})
            for n, (wrong, selected) in states.items():
                total = n + stats["reviewed"]
                value = (wrong + stats["false_accepts"], {**selected, kind: choice})
                if total <= budget and (total not in updated or value[0] < updated[total][0]):
                    updated[total] = value
        states = updated
    if not states:
        raise ValueError("no capacity-feasible diagnostic policy")
    feasible = [(n, v) for n, v in states.items() if v[0] / (len(cal) - n) <= 0.001]
    _, (_, policy) = min(feasible or list(states.items()), key=lambda item: (item[1][0], item[0]))
    flags = {
        r["key"]: bool(decide(r, policy[r["kind"]])) if r["kind"] in policy else baseline_flag(r)
        for r in rows
    }
    baseline = {r["key"]: baseline_flag(r) for r in rows}
    report = {
        "status": "development diagnostic only; Gate B unaccepted",
        "policy": policy,
        "calibration_target_met": bool(feasible),
        "silent_error_denominator": "accepted critical fields",
        "partitions": {},
    }
    for part, group in (("calibration", cal), ("check", check)):
        result = {
            "baseline": review_stats(group, baseline),
            "candidate": review_stats(group, flags),
            "by_kind": {},
        }
        for kind in sorted({r["kind"] for r in group}):
            subset = [r for r in group if r["kind"] == kind]
            result["by_kind"][kind] = {
                "baseline": review_stats(subset, baseline),
                "candidate": review_stats(subset, flags),
            }
        dates = [r for r in group if r["kind"] == "date"]
        result["date_scoring"] = {
            "n": len(dates),
            "surface_correct": sum(not surface_wrong[r["key"]] for r in dates),
            "canonical_correct": sum(not r["wrong"] for r in dates),
            "ambiguous_predictions": sum(len(date_candidates(r["prediction"])) > 1 for r in dates),
            "surface_wrong_canonical_correct": sum(
                bool(surface_wrong[r["key"]] and not r["wrong"]) for r in dates
            ),
            "baseline_accepted_surface_mismatches": sum(
                bool(not baseline[r["key"]] and surface_wrong[r["key"]]) for r in dates
            ),
            "baseline_accepted_canonical_errors": sum(
                bool(not baseline[r["key"]] and r["wrong"]) for r in dates
            ),
        }
        report["partitions"][part] = result
    currency_errors = [
        {
            "key": r["key"],
            "label": r["label"],
            "prediction": r["prediction"],
            "label_value": currency_value(r["label"]),
            "prediction_value": currency_value(r["prediction"]),
            "confidence": r["confidence"],
            "baseline_review": baseline[r["key"]],
            "candidate_review": flags[r["key"]],
        }
        for r in check
        if r["kind"] == "currency" and (r["wrong"] or surface_wrong[r["key"]])
    ]
    report["currency_errors_check"] = currency_errors
    out.mkdir()
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with (out / "decisions.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "key",
                "partition",
                "kind",
                "surface_wrong",
                "business_wrong",
                "baseline_review",
                "candidate_review",
            ],
        )
        writer.writeheader()
        for r in rows:
            k = r["key"]
            writer.writerow(
                {
                    "key": k,
                    "partition": r["partition"],
                    "kind": r["kind"],
                    "surface_wrong": surface_wrong[k],
                    "business_wrong": r["wrong"],
                    "baseline_review": baseline[k],
                    "candidate_review": flags[k],
                }
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("names", "candidate", "review", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.names, args.candidate, args.review, args.out)
    print(
        json.dumps(
            {"policy": report["policy"], "check": report["partitions"]["check"]["candidate"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

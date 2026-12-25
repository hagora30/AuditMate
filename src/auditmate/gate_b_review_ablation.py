"""Compare fixed safeguards and calibrate on saved development predictions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from auditmate.gate_b_business_review import business_equal, currency_value, unambiguous_date
from auditmate.gate_b_hybrid_review import error_pattern, evidence_for, id_valid, load
from auditmate.gate_b_multiocr_compare import read_rows, review_stats
from auditmate.gate_b_routing import read_predictions
from auditmate.gate_b_signals import name_value


def run(root: Path, names: Path, candidate: Path, review: Path, previous: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    rows = load(root, names, candidate, review)
    prior = {r["key"]: r for r in read_rows(previous)}
    if prior.keys() != {r["key"] for r in rows}:
        raise ValueError("previous decision keys differ")
    pretrained = read_predictions(candidate)
    for r in rows:
        if r["kind"] == "name":
            r["alternate"] = pretrained[r["key"]]["pretrained"]
    evidence = evidence_for(rows)
    for r in rows:
        r["wrong"] = int(not business_equal(r))
    groups = {
        part: [r for r in rows if r["partition"] == part] for part in ("calibration", "check")
    }

    def decide(r, policy):
        kind, key = r["kind"], r["key"]
        if kind not in policy:
            return r["baseline_review"]
        threshold, mode = policy[kind]
        score = r["confidence"]
        fixed = [f for f in r["flags"].split("|") if f and f != "low_or_invalid_confidence"]
        if fixed or not r["prediction"].strip() or not math.isfinite(score) or not 0 <= score <= 1:
            return True
        if score < threshold:
            return True
        if kind == "name" and mode == "support" and not evidence[key]["name_support"]:
            return True
        if (
            kind == "name"
            and mode == "support_or_agreement"
            and not (evidence[key]["name_support"] or evidence[key]["name_model_agree"])
        ):
            return True
        if kind == "id" and (
            not id_valid(r["field"], r["prediction"])
            or mode == "checks"
            and evidence[key]["id_conflict"]
        ):
            return True
        if kind == "date" and unambiguous_date(r["prediction"]) is None:
            return True
        if kind == "currency" and currency_value(r["prediction"]) is None:
            return True
        return False

    # Reproduce the preceding diagnostic policy exactly for the ablation baseline.
    old = {k: v["candidate_review"] == "True" for k, v in prior.items()}
    base_policy = {
        "name": (0.9, "none"),
        "date": (0.8, "none"),
        "id": (0.8, "format"),
        "currency": (0, "none"),
    }
    strict = {**base_policy, "name": (0, "support")}
    variants = {
        "previous": old,
        "name_support_only": {
            r["key"]: decide(r, strict) if r["kind"] == "name" else old[r["key"]] for r in rows
        },
        "id_peer_check_only": {
            r["key"]: decide(r, {**base_policy, "id": (0.8, "checks")})
            if r["kind"] == "id"
            else old[r["key"]]
            for r in rows
        },
        "strict_names_and_id_peer": {
            r["key"]: decide(r, {**strict, "id": (0.8, "checks")}) for r in rows
        },
    }
    # Select policies using calibration only. Hard validity rules cannot be disabled.
    choices = {
        "name": [
            (t, mode)
            for t in (0, 0.9, 0.95, 0.98)
            for mode in ("none", "support", "support_or_agreement")
        ],
        "date": [(t, "none") for t in (0, 0.8, 0.9, 0.95, 0.98, 0.995)],
        "id": [(t, m) for t in (0, 0.8, 0.9, 0.95, 0.98, 0.995) for m in ("format", "checks")],
        "currency": [(0, "none")],
    }
    cal = groups["calibration"]
    other = [r for r in cal if r["kind"] not in choices]
    initial = review_stats(other, {r["key"]: r["baseline_review"] for r in other})
    states = {initial["reviewed"]: (initial["false_accepts"], {})}
    for kind, options in choices.items():
        subset = [r for r in cal if r["kind"] == kind]
        updated = {}
        for choice in options:
            stats = review_stats(subset, {r["key"]: decide(r, {kind: choice}) for r in subset})
            for count, (wrong, policy) in states.items():
                total = count + stats["reviewed"]
                value = (wrong + stats["false_accepts"], {**policy, kind: choice})
                if total not in updated or value[0] < updated[total][0]:
                    updated[total] = value
        states = updated
    capacity = [(n, v) for n, v in states.items() if n <= len(cal) // 5]
    feasible = [(n, v) for n, v in capacity if n < len(cal) and v[0] / (len(cal) - n) <= 0.001]
    # If safeguards exceed capacity, report the minimum-review diagnostic.
    pool = feasible or capacity or [(min(states), states[min(states)])]
    _, (_, policy) = min(pool, key=lambda x: (x[1][0], x[0]))
    variants["recalibrated"] = {r["key"]: decide(r, policy) for r in rows}

    def summarize(group, flags):
        return {
            "overall": review_stats(group, flags),
            "by_kind": {
                k: review_stats([r for r in group if r["kind"] == k], flags)
                for k in sorted({r["kind"] for r in group})
            },
        }

    report = {
        "status": "development only; Gate B unaccepted",
        "policy": policy,
        "calibration_target_met": bool(feasible),
        "calibration_capacity_feasible": bool(capacity),
        "results": {
            part: {name: summarize(group, flags) for name, flags in variants.items()}
            for part, group in groups.items()
        },
    }
    name_cases, id_cases = [], []
    for r in groups["check"]:
        key = r["key"]
        if r["kind"] == "name" and not old[key] and r["wrong"]:
            peers = [
                p
                for p in rows
                if p["kind"] == "name"
                and p["transaction_id"] == r["transaction_id"]
                and p["key"] != key
                and p["key"].rsplit("#", 1)[0] != key.rsplit("#", 1)[0]
                and name_value(p["prediction"]) == name_value(r["prediction"])
            ]
            name_cases.append(
                {
                    "key": key,
                    "label": r["label"],
                    "prediction": r["prediction"],
                    "confidence": r["confidence"],
                    "support": evidence[key]["name_support"],
                    "same_wrong_other_document_keys": [p["key"] for p in peers],
                    "edits": error_pattern(r["label"], r["prediction"], "name")["edits"],
                }
            )
        if r["kind"] == "id" and old[key]:
            id_cases.append(
                {
                    "key": key,
                    "valid_format": id_valid(r["field"], r["prediction"]),
                    "wrong": r["wrong"],
                    "confidence": r["confidence"],
                    "peer_conflict": evidence[key]["id_conflict"],
                }
            )
    report["name_cases"] = name_cases
    report["reviewed_id_summary"] = {
        "n": len(id_cases),
        "correct": sum(not r["wrong"] for r in id_cases),
        "valid_format": sum(r["valid_format"] for r in id_cases),
        "peer_conflicts": sum(r["peer_conflict"] for r in id_cases),
        "wrong": sum(r["wrong"] for r in id_cases),
    }
    out.mkdir()
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with (out / "reviewed_ids.json").open("x", encoding="utf-8") as f:
        json.dump(id_cases, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("names", "candidate", "review", "previous", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.names, args.candidate, args.review, args.previous, args.out)
    print(
        json.dumps(
            {
                "policy": report["policy"],
                "target": report["calibration_target_met"],
                "check": {k: v["overall"] for k, v in report["results"]["check"].items()},
                "ids": report["reviewed_id_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

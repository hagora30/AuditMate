"""Audit fixed review recovery rules using saved train/dev predictions."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from auditmate.gate_b_business_review import business_equal
from auditmate.gate_b_hybrid_review import evidence_for, load
from auditmate.gate_b_multiocr_compare import read_rows, review_stats
from auditmate.gate_b_signals import date_value
from auditmate.text_norm import date_candidates, normalise_text, to_western_digits


def numeric_parts(text: str):
    s = to_western_digits(normalise_text(text))
    m = re.fullmatch(r"([0-9]{1,2})([/.-])([0-9]{1,2})\2([0-9]{4})", s)
    return m.groups() if m else None


def date_evidence(rows: list[dict]) -> dict:
    """Infer day/month order only from other unambiguous dates on the same page."""
    docs = defaultdict(list)
    for r in rows:
        if r["kind"] == "date":
            docs[r["key"].rsplit("#", 1)[0]].append(r)
    result = {}
    for group in docs.values():
        for r in group:
            pred = r["prediction"]
            candidates = date_candidates(pred)
            parts = numeric_parts(pred)
            evidence = []
            orders = set()
            if parts:
                for peer in group:
                    if peer["key"] == r["key"]:
                        continue
                    p = numeric_parts(peer["prediction"])
                    if not p or p[1] != parts[1] or len(date_candidates(peer["prediction"])) != 1:
                        continue
                    if not math.isfinite(peer["confidence"]) or not 0.95 <= peer["confidence"] <= 1:
                        continue
                    if int(p[0]) > 12:
                        orders.add("dmy")
                    elif int(p[2]) > 12:
                        orders.add("mdy")
                    else:
                        continue
                    evidence.append(peer["key"])
            order = next(iter(orders)) if len(orders) == 1 else None
            resolved = date_candidates(pred, order) if order and parts else set()
            if len(candidates) == 1:
                status = "unambiguous"
            elif not candidates:
                status = "invalid"
            elif len(resolved) == 1:
                status = "document_order"
            else:
                status = "ambiguous"
            result[r["key"]] = {
                "status": status,
                "order": order,
                "evidence_keys": evidence,
                "resolved": next(iter(resolved)).isoformat() if len(resolved) == 1 else None,
            }
    return result


def run(root: Path, names: Path, candidate: Path, review: Path, previous: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    rows = load(root, names, candidate, review)
    prior = {r["key"]: r for r in read_rows(previous)}
    if prior.keys() != {r["key"] for r in rows}:
        raise ValueError("previous decisions differ")
    easy = {}
    for r in read_rows(names):
        if r["engine"] == "easyocr":
            if r["key"] in easy:
                raise ValueError("duplicate EasyOCR prediction")
            easy[r["key"]] = r
    if easy.keys() != {r["key"] for r in rows if r["kind"] == "name"}:
        raise ValueError("EasyOCR name keys differ")
    for r in rows:
        if r["kind"] == "name":
            r["alternate"] = easy[r["key"]]["prediction"]
    evidence = evidence_for(rows)
    dates = date_evidence(rows)
    for r in rows:
        r["wrong"] = int(not business_equal(r))

    # Match the strict-name ablation, retaining all other decisions.
    strict = {}
    for r in rows:
        key = r["key"]
        strict[key] = prior[key]["candidate_review"] == "True"
        if r["kind"] == "name":
            fixed = [f for f in r["flags"].split("|") if f and f != "low_or_invalid_confidence"]
            strict[key] = bool(
                fixed
                or not r["prediction"].strip()
                or not math.isfinite(r["confidence"])
                or not 0 <= r["confidence"] <= 1
                or not evidence[key]["name_support"]
            )

    # Evaluate a fixed document-order hypothesis on calibration only. A peer
    # is evidence of order, never evidence that the target transcription is right.
    def recoverable(r):
        key = r["key"]
        if r["kind"] != "date":
            return False
        d = dates[key]
        return (
            r["kind"] == "date"
            and strict[key]
            and d["status"] == "document_order"
            and math.isfinite(r["confidence"])
            and 0.95 <= r["confidence"] <= 1
            and not any(
                f
                for f in r["flags"].split("|")
                if f and f not in {"low_or_invalid_confidence", "invalid_date"}
            )
        )

    cal_recovered = [r for r in rows if r["partition"] == "calibration" and recoverable(r)]
    cal_date_errors = sum(
        dates[r["key"]]["resolved"] != date_value(r["label"]) for r in cal_recovered
    )
    # No independent source contract is available. Even zero observed errors
    # cannot establish a reliable format guarantee from a small calibration set.
    # Report the peer-order results as conditional, never as proven safe.
    conditional = dict(strict)
    for r in rows:
        if recoverable(r):
            conditional[r["key"]] = False

    # Agreement is an additional veto, not a replacement for strict support.
    agreed = dict(conditional)
    for r in rows:
        if r["kind"] == "name" and not conditional[r["key"]]:
            agreed[r["key"]] = not evidence[r["key"]]["name_model_agree"]
    variants = {
        "strict_names": strict,
        "conditional_date_recovery": conditional,
        "conditional_dates_plus_name_agreement": agreed,
    }

    def summarize(group, flags):
        # Score a recovered date using the actual resolved value, not the
        # original unambiguous-only score.
        scored = [
            {**r, "wrong": int(dates[r["key"]]["resolved"] != date_value(r["label"]))}
            if r["kind"] == "date" and strict[r["key"]] and not flags[r["key"]]
            else r
            for r in group
        ]
        return {
            "overall": review_stats(scored, flags),
            "by_kind": {
                k: review_stats([r for r in scored if r["kind"] == k], flags)
                for k in sorted({r["kind"] for r in scored})
            },
        }

    check = [r for r in rows if r["partition"] == "check"]
    referrals = [r for r in check if r["kind"] == "date" and strict[r["key"]]]
    audit = []
    for r in referrals:
        key = r["key"]
        d = dates[key]
        audit.append(
            {
                "key": key,
                "prediction": r["prediction"],
                **d,
                "passes_fixed_recovery_rule": recoverable(r),
                "resolved_matches_label_for_scoring_only": (
                    d["resolved"] == date_value(r["label"]) if d["resolved"] else None
                ),
            }
        )
    agreement = Counter(
        (evidence[r["key"]]["name_model_agree"], evidence[r["key"]]["name_support"], r["wrong"])
        for r in check
        if r["kind"] == "name"
    )
    report = {
        "status": "diagnostic only; peer date order is conditional, not trusted metadata",
        "proven_safe_date_recoveries": 0,
        "date_audit_counts": dict(Counter(a["status"] for a in audit)),
        "date_recovery_candidates": sum(a["passes_fixed_recovery_rule"] for a in audit),
        "calibration_conditional_date_n": len(cal_recovered),
        "calibration_conditional_date_errors": cal_date_errors,
        "check_conditional_date_errors": sum(
            a["passes_fixed_recovery_rule"] and not a["resolved_matches_label_for_scoring_only"]
            for a in audit
        ),
        "name_agreement_counts": {str(k): v for k, v in agreement.items()},
        "results": {name: summarize(check, flags) for name, flags in variants.items()},
    }
    out.mkdir()
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with (out / "date_audit.json").open("x", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("names", "candidate", "review", "previous", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.names, args.candidate, args.review, args.previous, args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()

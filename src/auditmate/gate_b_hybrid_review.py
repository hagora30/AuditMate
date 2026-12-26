"""Calibrate a diagnostic review policy on saved train/dev hybrid predictions."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from auditmate.gate_b_bidi import text_equal
from auditmate.gate_b_candidate import load_dev
from auditmate.gate_b_multiocr_compare import read_rows, review_stats
from auditmate.gate_b_routing import read_predictions
from auditmate.gate_b_signals import date_value, signals
from auditmate.ocr_metrics import fold_text


def id_valid(field: str, prediction: str) -> bool:
    """Check the synthetic generator's ID formats without guessing characters."""
    prefixes = {
        "po_number": "PO|PUR|ORD",
        "invoice_number": "INV|SI|TX",
        "delivery_number": "DN|DLV|GRN",
    }
    if field not in prefixes:
        return False
    suffix = r"-[0-9]" if field == "delivery_number" else ""
    return bool(
        re.fullmatch(rf"(?:{prefixes[field]})-[0-9]{{4}}-[0-9]{{5}}{suffix}", fold_text(prediction))
    )


def evidence_for(rows: list[dict]) -> dict:
    """All evidence uses predictions and document metadata, never labels."""
    evidence = signals(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["transaction_id"]].append(r)
    for group in groups.values():
        po = [r for r in group if r["field"] == "po_number"]
        for r in group:
            s = evidence[r["key"]]
            s["id_invalid"] = r["kind"] == "id" and not id_valid(r["field"], r["prediction"])
            # Only PO numbers recur with the same meaning across documents.
            s["id_conflict"] = bool(
                r["field"] == "po_number"
                and any(
                    p["key"].rsplit("#", 1)[0] != r["key"].rsplit("#", 1)[0]
                    and fold_text(p["prediction"]) != fold_text(r["prediction"])
                    for p in po
                )
            )
    return evidence


def flag(row: dict, evidence: dict, base: list[str], policy: dict) -> list[str]:
    """Apply a field policy; missing or invalid confidence always requires review."""
    kind = row["kind"]
    if kind not in policy:
        return base
    threshold, mode = policy[kind]
    score = row["confidence"]
    flags = [f for f in base if f != "low_or_invalid_confidence"]
    if not row["prediction"].strip():
        flags.append("empty")
    if not math.isfinite(score) or not 0 <= score <= 1 or score < threshold:
        flags.append("low_or_invalid_confidence")
    if kind == "name":
        if mode == "support" and not evidence["name_support"]:
            flags.append("name_no_peer_support")
        if mode == "conflict" and evidence["name_conflict"]:
            flags.append("name_peer_conflict")
    if kind == "date" and mode == "checks":
        if evidence["date_invalid"]:
            flags.append("date_format")
        if evidence["date_order"]:
            flags.append("date_order")
    if kind == "id" and mode in {"format", "checks"}:
        if evidence["id_invalid"]:
            flags.append("id_format")
        if mode == "checks" and evidence["id_conflict"]:
            flags.append("id_peer_conflict")
    return sorted(set(flags))


def load(root: Path, names: Path, candidate: Path, review: Path) -> list[dict]:
    dev = {r["key"]: r for r in load_dev(root)}
    preds = read_predictions(candidate)
    saved = read_rows(review)
    surya = {}
    for r in read_rows(names):
        if r["engine"] == "surya":
            if r["key"] in surya:
                raise ValueError("duplicate Surya key")
            surya[r["key"]] = r
    if (
        len(saved) != len(dev)
        or {r["key"] for r in saved} != dev.keys()
        or preds.keys() != dev.keys()
    ):
        raise ValueError("development keys differ")
    if surya.keys() != {k for k, e in dev.items() if e["kind"] == "name"}:
        raise ValueError("Surya name keys differ")
    rows = []
    for raw in saved:
        r = dict(raw)
        k = r["key"]
        e = dev[k]
        if (
            r["label"] != e["label"]
            or r["kind"] != e["kind"]
            or preds[k]["routed"] != r["prediction"]
        ):
            raise ValueError("candidate mismatch")
        r["confidence"] = float(r["confidence"])
        r["wrong"] = int(r["wrong"])
        r["baseline_review"] = r["decision"] == "review"
        r["baseline_prediction"] = r["prediction"]
        if r["kind"] == "name":
            p = surya[k]
            if p["label"] != r["label"]:
                raise ValueError("Surya label mismatch")
            r["prediction"] = p["prediction"]
            try:
                r["confidence"] = float(p["confidence"])
            except ValueError:
                r["confidence"] = float("nan")
            r["wrong"] = int(not text_equal(r["prediction"], r["label"]))
        rows.append(r)
    return rows


def error_pattern(label: str, prediction: str, kind: str) -> dict:
    a, b = fold_text(label), fold_text(prediction)
    edits = [
        {"op": op, "reference": a[i:j], "prediction": b[k:end]}
        for op, i, j, k, end in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        if op != "equal"
    ]
    if kind == "date" and date_value(label) and date_value(prediction):
        da, db = date_value(label), date_value(prediction)
        category = "date_component_error"
        if da == db:
            category = "surface_only"
        elif da[0:4] == db[0:4] and da[5:7] == db[8:10] and da[8:10] == db[5:7]:
            category = "day_month_swap"
    elif kind == "date" and not date_value(prediction):
        category = "invalid_date"
    elif len(a) > len(b):
        category = "missing_characters"
    elif len(b) > len(a):
        category = "extra_characters"
    else:
        category = "substitution_or_reordering"
    return {"category": category, "edits": edits}


def canonical_date_stats(rows: list[dict], flags: dict[str, bool]) -> dict:
    """Report semantic date errors separately from the frozen surface score."""
    dates = [r for r in rows if r["kind"] == "date"]
    accepted = [r for r in dates if not flags[r["key"]]]
    equivalent = sum(
        bool(date_value(r["label"]) and date_value(r["label"]) == date_value(r["prediction"]))
        for r in accepted
    )
    return {
        "n": len(dates),
        "accepted": len(accepted),
        "canonical_wrong_accepted": len(accepted) - equivalent,
        "surface_wrong_but_canonical_equal": sum(
            bool(
                r["wrong"]
                and date_value(r["label"])
                and date_value(r["label"]) == date_value(r["prediction"])
            )
            for r in accepted
        ),
    }


def run(root: Path, names: Path, candidate: Path, review: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    rows = load(root, names, candidate, review)
    evidence = evidence_for(rows)
    # Keep the published hybrid baseline: Paddle's original decisions except
    # Surya names use the previously selected 0.95 token-score threshold.
    baseline = {
        r["key"]: (
            not math.isfinite(r["confidence"])
            or r["confidence"] < 0.95
            or not 0 <= r["confidence"] <= 1
            or not r["prediction"].strip()
        )
        if r["kind"] == "name"
        else r["baseline_review"]
        for r in rows
    }
    # Rebuild original non-confidence checks from the hybrid predictions.
    # Saved flags retain the original fixed rules for other field kinds.
    fixed = {}
    for r in rows:
        old = [
            f
            for f in r["flags"].split("|")
            if f and (r["kind"] not in {"name", "date", "id"} or f != "low_or_invalid_confidence")
        ]
        fixed[r["key"]] = old
    cal = [r for r in rows if r["partition"] == "calibration"]
    check = [r for r in rows if r["partition"] == "check"]
    if not cal or not check:
        raise ValueError("empty development partition")
    # Enumerate policies per field independently, then use a small dynamic
    # program over the number reviewed. Optimize only on calibration labels.
    options = {
        "name": [
            (t, m) for t in (0, 0.9, 0.95, 0.98, 0.995) for m in ("none", "support", "conflict")
        ],
        "date": [(t, m) for t in (0.8, 0.9, 0.95, 0.98, 0.995) for m in ("none", "checks")],
        "id": [(t, m) for t in (0.8, 0.9, 0.95, 0.98, 0.995) for m in ("none", "format", "checks")],
    }
    budget = len(cal) // 5
    untouched = [r for r in cal if r["kind"] not in options]
    initial = review_stats(untouched, baseline)
    states = {initial["reviewed"]: (initial["false_accepts"], {})}
    for kind, choices in options.items():
        group = [r for r in cal if r["kind"] == kind]
        updated = {}
        for choice in choices:
            policy = {kind: choice}
            flags = {
                r["key"]: bool(flag(r, evidence[r["key"]], fixed[r["key"]], policy)) for r in group
            }
            stats = review_stats(group, flags)
            for n, (wrong, selected) in states.items():
                total = n + stats["reviewed"]
                value = (wrong + stats["false_accepts"], {**selected, kind: choice})
                if total <= budget and (total not in updated or value[0] < updated[total][0]):
                    updated[total] = value
        states = updated
    if not states:
        raise ValueError("no policy meets calibration review capacity")
    _, (_, policy) = min(states.items(), key=lambda item: (item[1][0], item[0]))
    new_flags = {r["key"]: bool(flag(r, evidence[r["key"]], fixed[r["key"]], policy)) for r in rows}
    report = {
        "status": "development diagnostic only; Gate B unaccepted",
        "policy": policy,
        "objective": "minimize calibration false accepts under 20% review",
        "denominator": "wrong accepted / accepted critical fields",
        "partitions": {},
    }
    errors = []
    for part, group in (("calibration", cal), ("check", check)):
        result = {
            "baseline": review_stats(group, baseline),
            "candidate": review_stats(group, new_flags),
            "by_kind": {},
            "canonical_date_diagnostic": {
                "baseline": canonical_date_stats(group, baseline),
                "candidate": canonical_date_stats(group, new_flags),
            },
        }
        for kind in sorted({r["kind"] for r in group}):
            subset = [r for r in group if r["kind"] == kind]
            result["by_kind"][kind] = {
                "baseline": review_stats(subset, baseline),
                "candidate": review_stats(subset, new_flags),
            }
        report["partitions"][part] = result
    for r in check:
        if (
            r["kind"] in options
            and r["wrong"]
            and (not baseline[r["key"]] or not new_flags[r["key"]])
        ):
            errors.append(
                {
                    "key": r["key"],
                    "kind": r["kind"],
                    "label": r["label"],
                    "prediction": r["prediction"],
                    "confidence": r["confidence"],
                    "baseline_accepted": not baseline[r["key"]],
                    "candidate_accepted": not new_flags[r["key"]],
                    "evidence": evidence[r["key"]],
                    **error_pattern(r["label"], r["prediction"], r["kind"]),
                }
            )
    out.mkdir()
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with (out / "check_errors.json").open("x", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    with (out / "decisions.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["key", "partition", "kind", "wrong", "baseline_review", "candidate_flags"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "key": r["key"],
                    "partition": r["partition"],
                    "kind": r["kind"],
                    "wrong": r["wrong"],
                    "baseline_review": baseline[r["key"]],
                    "candidate_flags": "|".join(
                        flag(r, evidence[r["key"]], fixed[r["key"]], policy)
                    ),
                }
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("names", "candidate", "review", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.names, args.candidate, args.review, args.out), indent=2))


if __name__ == "__main__":
    main()

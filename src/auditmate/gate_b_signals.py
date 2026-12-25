"""Explore field specific review signals on saved train/dev decisions only.

Transaction IDs stand in for verified document links. No label is used to
construct signals. Scores retain the existing folded exact contract.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from auditmate.field_canon import parse_date
from auditmate.gate_b_review import consistency, partition, reasons
from auditmate.ocr_metrics import edit_distance, fold_text


def date_value(text: str) -> str | None:
    """Parse only complete date surfaces; reject stray text and extra numbers."""
    s = fold_text(text)
    if not re.fullmatch(
        r"(?:[0-9]{1,4}[-/.][0-9]{1,2}[-/.][0-9]{1,4}|"
        r"[0-9]{1,2} [^\W\d_]+ [0-9]{4})",
        s,
    ):
        return None
    return parse_date(s)


def name_value(text: str) -> str:
    """Keep order and spelling; do not use fuzzy matches as proof of identity."""
    return fold_text(text).casefold()


def signals(rows: list[dict]) -> dict:
    """Build prediction-only evidence using distinct documents in a transaction."""
    result = {
        r["key"]: {
            "name_support": False,
            "name_conflict": False,
            "name_peers": 0,
            "name_near_only": False,
            "name_model_agree": False,
            "name_model_available": False,
            "date_invalid": False,
            "date_order": False,
        }
        for r in rows
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["transaction_id"]].append(r)
    for group in groups.values():
        for r in group:
            s = result[r["key"]]
            if r["kind"] == "name":
                if "alternate" in r:
                    s["name_model_available"] = bool(r["alternate"].strip())
                    s["name_model_agree"] = bool(
                        r["alternate"].strip()
                        and name_value(r["prediction"]) == name_value(r["alternate"])
                    )
                doc = r["key"].rsplit("#", 1)[0]
                peers = [
                    p
                    for p in group
                    if p["kind"] == "name"
                    and p["field"] == r["field"]
                    and p["key"].rsplit("#", 1)[0] != doc
                ]
                value = name_value(r["prediction"])
                matches = [p for p in peers if value and name_value(p["prediction"]) == value]
                s["name_support"] = bool(matches)
                s["name_peers"] = len(peers)
                s["name_conflict"] = any(name_value(p["prediction"]) != value for p in peers)
                # Near matches are evidence for review, never automatic corrections.
                s["name_near_only"] = bool(
                    value
                    and peers
                    and not matches
                    and any(
                        0 < edit_distance(value, name_value(p["prediction"])) <= 2 for p in peers
                    )
                )
            elif r["kind"] == "date":
                s["date_invalid"] = date_value(r["prediction"]) is None
        # These relationships are review hints; exceptions are possible.
        for early, late in (
            ("invoice_date", "due_date"),
            ("po_date", "requested_delivery_date"),
            ("po_date", "delivery_date"),
        ):
            first = [r for r in group if r["field"] == early]
            last = [r for r in group if r["field"] == late]
            if len(first) == len(last) == 1:
                a, b = date_value(first[0]["prediction"]), date_value(last[0]["prediction"])
                if a and b and a > b:
                    result[first[0]["key"]]["date_order"] = True
                    result[last[0]["key"]]["date_order"] = True
    return result


def flags(row: dict, evidence: dict, base: list[str], params: dict) -> list[str]:
    """Apply field thresholds and optional evidence to the diagnostic baseline."""
    kind = row["kind"]
    threshold = params.get(kind + "_confidence", 0.9)
    out = [f for f in base if f != "low_or_invalid_confidence"]
    out += [f for f in reasons(row, threshold, 0, []) if f not in out]
    if kind == "name":
        policy = params["name_policy"]
        if policy == "unsupported" and not evidence["name_support"]:
            out.append("name_no_peer_support")
        if policy == "conflicting" and evidence["name_peers"] and not evidence["name_support"]:
            out.append("name_peer_conflict")
        if policy == "near" and evidence["name_near_only"]:
            out.append("name_near_peer")
        if (
            policy == "unsupported_low"
            and not evidence["name_support"]
            and row["confidence"] < 0.97
        ):
            out.append("name_no_peer_support_low_confidence")
        if policy == "model_agreement" and not evidence["name_model_agree"]:
            out.append("name_models_disagree_or_missing")
        if policy == "support_or_agreement" and not (
            evidence["name_support"] or evidence["name_model_agree"]
        ):
            out.append("name_no_corroboration")
    if kind == "date" and params["date_evidence"]:
        if evidence["date_invalid"]:
            out.append("date_format")
        if evidence["date_order"]:
            out.append("date_order")
    return sorted(set(out))


def evaluate(rows: list[dict], evidence: dict, base: dict, params: dict | None) -> dict:
    decisions = [
        (
            r,
            bool(
                reasons(r, 0.9, 0, base[r["key"]])
                if params is None
                else flags(r, evidence[r["key"]], base[r["key"]], params)
            ),
        )
        for r in rows
    ]
    accepted = [r for r, review in decisions if not review]
    correct = sum(not r["wrong"] for r in rows)
    fa = sum(r["wrong"] for r in accepted)
    fr = sum(not r["wrong"] for r, review in decisions if review)
    return {
        "n": len(rows),
        "reviewed": len(rows) - len(accepted),
        "accepted": len(accepted),
        "false_accepts": fa,
        "false_rejections": fr,
        "review_fraction": (len(rows) - len(accepted)) / len(rows) if rows else None,
        "silent_error_rate": fa / len(accepted) if accepted else None,
        "false_rejection_rate": fr / correct if correct else None,
    }


def run(source: Path, out: Path, alternates: Path | None = None) -> dict:
    if out.exists():
        raise FileExistsError(out)
    with source.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["key"] for r in rows}) != len(rows) or not rows:
        raise ValueError("empty or duplicate decisions")
    for r in rows:
        r["confidence"], r["detail"], r["wrong"] = (
            float(r["confidence"]),
            float(r["detail"]),
            int(r["wrong"]),
        )
        if r["partition"] != partition(r["transaction_id"]):
            raise ValueError("unexpected development partition")
    if alternates is not None:
        with alternates.open(encoding="utf-8", newline="") as f:
            other = list(csv.DictReader(f))
        by_key = {r["key"]: r for r in other}
        if len(by_key) != len(other) or by_key.keys() != {r["key"] for r in rows}:
            raise ValueError("alternate keys differ")
        for r in rows:
            alt = by_key[r["key"]]
            if alt["label"] != r["label"] or alt["routed"] != r["prediction"]:
                raise ValueError("alternate label or candidate mismatch")
            r["alternate"] = alt["pretrained"]
    evidence = signals(rows)
    base = consistency(rows)
    cal = [r for r in rows if r["partition"] == "calibration"]
    check = [r for r in rows if r["partition"] == "check"]
    grid = []
    for n, d, policy, de in itertools.product(
        (0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99),
        (0.8, 0.9, 0.95, 0.98, 0.99),
        (
            (
                "none",
                "unsupported",
                "conflicting",
                "near",
                "unsupported_low",
                "model_agreement",
                "support_or_agreement",
            )
            if alternates
            else ("none", "unsupported", "conflicting", "near", "unsupported_low")
        ),
        (False, True),
    ):
        p = {"name_confidence": n, "date_confidence": d, "name_policy": policy, "date_evidence": de}
        grid.append((p, evaluate(cal, evidence, base, p)))
    feasible = [(p, m) for p, m in grid if m["accepted"] and m["review_fraction"] <= 0.2]
    best = (
        min(feasible, key=lambda x: (x[1]["silent_error_rate"], x[1]["review_fraction"]))
        if feasible
        else None
    )
    params = best[0] if best else None
    report = {
        "status": "development only; Gate B unaccepted",
        "selected": params,
        "target_met_on_calibration": bool(best and best[1]["silent_error_rate"] <= 0.001),
        "grid_size": len(grid),
        "capacity_feasible": len(feasible),
        "scoring": "existing folded exact except numeric amounts; silent wrong / accepted",
        "baseline": {},
        "candidate": {},
        "diagnostics": {},
        "alternate_model_required": bool(
            params and params["name_policy"] in {"model_agreement", "support_or_agreement"}
        ),
    }
    for part, group in (("calibration", cal), ("check", check)):
        report["baseline"][part] = evaluate(group, evidence, base, None)
        report["candidate"][part] = evaluate(group, evidence, base, params) if params else None
        report["diagnostics"][part] = {}
        for kind in ("name", "date"):
            subset = [r for r in group if r["kind"] == kind]
            info = {"n": len(subset), "wrong": sum(r["wrong"] for r in subset)}
            if kind == "date":
                info["same_canonical_date_but_folded_wrong"] = sum(
                    bool(
                        date_value(r["label"])
                        and date_value(r["label"]) == date_value(r["prediction"])
                    )
                    and r["wrong"]
                    for r in subset
                )
            else:
                info["peer_support_by_correctness"] = dict(
                    Counter(
                        f"support={evidence[r['key']]['name_support']},wrong={r['wrong']}"
                        for r in subset
                    )
                )
            info["baseline"] = evaluate(subset, evidence, base, None)
            info["candidate"] = evaluate(subset, evidence, base, params) if params else None
            report["diagnostics"][part][kind] = info
    out.mkdir()
    with (out / "decisions.csv").open("x", encoding="utf-8", newline="") as f:
        fields = [
            "key",
            "transaction_id",
            "field",
            "kind",
            "partition",
            "wrong",
            *next(iter(evidence.values())),
            "baseline_flags",
            "candidate_flags",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            key = r["key"]
            old = reasons(r, 0.9, 0, base[key])
            new = (
                flags(r, evidence[key], base[key], params)
                if params
                else ["no_capacity_feasible_candidate"]
            )
            writer.writerow(
                {
                    **{k: r[k] for k in fields[:6]},
                    **evidence[key],
                    "baseline_flags": "|".join(old),
                    "candidate_flags": "|".join(new),
                }
            )
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--alternates", type=Path, help="saved candidate predictions with pretrained column"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.out, args.alternates), indent=2))


if __name__ == "__main__":
    main()

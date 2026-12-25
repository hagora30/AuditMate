"""Development-only calibration of Gate B review decisions.

Confidence is a Paddle CTC score, not a probability of correctness. Thresholds
are exploratory and selected on a transaction partition of train/dev.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from auditmate.field_canon import parse_amount, parse_date
from auditmate.gate_b_bidi import LogicalPaddleRecognizer
from auditmate.gate_b_candidate import candidate_route, load_dev, output_text, quality_features
from auditmate.gate_b_routing import read_predictions
from auditmate.ocr_metrics import fold_text


def partition(transaction_id: str) -> str:
    """Stable transaction split within development; neither part is independent test data."""
    digest = hashlib.sha256(f"gate-b-review-v1:{transaction_id}".encode()).digest()
    return "calibration" if int.from_bytes(digest[:8], "big") % 2 == 0 else "check"


def amount_value(text: str) -> Decimal | None:
    """Reject malformed OCR before using the existing amount parser."""
    s = fold_text(text)
    if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{2})?", s, flags=re.ASCII):
        return None
    return parse_amount(s)


def consistency(rows: list[dict]) -> dict[str, list[str]]:
    """Use predicted totals only. Missing triples do not imply an arithmetic failure."""
    flags = {r["key"]: [] for r in rows}
    documents = defaultdict(dict)
    for r in rows:
        doc = r["key"].rsplit("#", 1)[0]
        field = r["field"]
        if field in {"subtotal", "tax_total", "total"}:
            if field in documents[doc]:
                raise ValueError("duplicate amount field in document")
            documents[doc][field] = r
    for fields in documents.values():
        if set(fields) != {"subtotal", "tax_total", "total"}:
            continue
        values = {k: amount_value(r["prediction"]) for k, r in fields.items()}
        if any(v is None for v in values.values()):
            reason = "unparseable_amount_group"
        elif abs(values["subtotal"] + values["tax_total"] - values["total"]) > Decimal("0.01"):
            reason = "amount_sum_mismatch"
        else:
            continue
        for r in fields.values():
            flags[r["key"]].append(reason)
    return flags


def reasons(row: dict, threshold: float, detail: float, checks: list[str]) -> list[str]:
    flags = list(checks)
    score = row["confidence"]
    if not math.isfinite(score) or not 0 <= score <= 1 or score < threshold:
        flags.append("low_or_invalid_confidence")
    if not row["prediction"].strip():
        flags.append("empty")
    if row["kind"] == "amount":
        if row["detail"] < detail:
            flags.append("low_detail")
        if amount_value(row["prediction"]) is None:
            flags.append("invalid_amount")
    if row["kind"] == "date" and parse_date(row["prediction"]) is None:
        flags.append("invalid_date")
    return flags


def measure(rows: list[dict], threshold: float, detail: float, checks: dict) -> dict:
    """False accept = wrong accepted; false rejection = correct sent to review."""
    decisions = [(r, bool(reasons(r, threshold, detail, checks[r["key"]]))) for r in rows]
    accepted = [r for r, flagged in decisions if not flagged]
    wrong = sum(r["wrong"] for r in accepted)
    false_reject = sum(not r["wrong"] for r, flagged in decisions if flagged)
    correct = sum(not r["wrong"] for r in rows)
    return {
        "n": len(rows),
        "reviewed": len(rows) - len(accepted),
        "accepted": len(accepted),
        "false_accepts": wrong,
        "false_rejections": false_reject,
        "review_fraction": (len(rows) - len(accepted)) / len(rows) if rows else None,
        "silent_error_rate": wrong / len(accepted) if accepted else None,
        "false_rejection_rate": false_reject / correct if correct else None,
    }


def breakdown(rows: list[dict], threshold: float, detail: float, checks: dict) -> dict:
    """Report errors by kind and flag; flag counts may overlap."""
    kinds = sorted({r["kind"] for r in rows})
    flags = defaultdict(lambda: {"wrong": 0, "correct": 0})
    for r in rows:
        for flag in reasons(r, threshold, detail, checks[r["key"]]):
            flags[flag]["wrong" if r["wrong"] else "correct"] += 1
    return {
        "by_kind": {
            k: measure([r for r in rows if r["kind"] == k], threshold, detail, checks)
            for k in kinds
        },
        "by_flag": dict(flags),
    }


def calibrate(rows: list[dict], checks: dict) -> dict:
    """Search a fixed grid on calibration only; report infeasibility explicitly."""
    grid = [
        ({"confidence_min": c, "detail_min": d}, measure(rows, c, d, checks))
        for c in (0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)
        for d in (0, 1, 2, 3, 4)
    ]
    feasible = [
        (p, m)
        for p, m in grid
        if m["accepted"] and m["review_fraction"] <= 0.2 and m["silent_error_rate"] <= 0.001
    ]
    capacity = [(p, m) for p, m in grid if m["accepted"] and m["review_fraction"] <= 0.2]
    # A capacity-only fallback is diagnostic, never a passing threshold.
    pool = feasible or capacity
    best = (
        min(pool, key=lambda item: (item[1]["silent_error_rate"], item[1]["review_fraction"]))
        if pool
        else None
    )
    return {
        "empirical_feasible": bool(feasible),
        "selected": best[0] if best else None,
        "calibration": best[1] if best else None,
        "grid": [{"parameters": p, **m} for p, m in grid],
    }


def collect(root: Path, model_dir: Path, candidate_csv: Path) -> list[dict]:
    from PIL import Image

    entries = load_dev(root)
    saved = read_predictions(candidate_csv)
    if set(saved) != {e["key"] for e in entries}:
        raise ValueError("candidate keys differ from development manifest")
    models = {"full": LogicalPaddleRecognizer(model_dir), "pretrained": LogicalPaddleRecognizer()}
    rows = []
    for e in entries:
        ref = saved[e["key"]]
        if ref["label"] != e["label"] or ref["kind"] != e["kind"]:
            raise ValueError("candidate label or kind mismatch")
        model = candidate_route(e["kind"])
        with Image.open(root / e["path"]) as image:
            raw, public, confidence = models[model].recognize_scored(image)
            pred = output_text(e["kind"], model, raw, public)
            features = quality_features(image)
        if pred != ref["routed"]:
            raise ValueError(f"candidate replay mismatch: {e['key']}")
        # Match existing field exact contract; amounts use numeric correctness.
        from auditmate.gate_b_bidi import text_equal
        from auditmate.gate_b_pilot import score_prediction

        wrong = (
            not score_prediction(e["label"], pred)["numeric_exact"]
            if e["kind"] == "amount"
            else not text_equal(pred, e["label"])
        )
        rows.append(
            {
                "key": e["key"],
                "transaction_id": e["transaction_id"],
                "field": e["field"],
                "kind": e["kind"],
                "label": e["label"],
                "prediction": pred,
                "confidence": confidence,
                **features,
                "wrong": int(wrong),
                "partition": partition(e["transaction_id"]),
            }
        )
    return rows


def run(root: Path, model_dir: Path, candidate_csv: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    rows = collect(root, model_dir, candidate_csv)
    checks = consistency(rows)
    cal = [r for r in rows if r["partition"] == "calibration"]
    check = [r for r in rows if r["partition"] == "check"]
    if not cal or not check:
        raise ValueError("empty development partition")
    result = calibrate(cal, checks)
    params = result["selected"]
    result["check"] = (
        measure(check, params["confidence_min"], params["detail_min"], checks) if params else None
    )
    result["status"] = "development only; Gate B unaccepted"
    result["denominator"] = "wrong accepted / accepted critical fields"
    if params:
        c, d = params["confidence_min"], params["detail_min"]
        result["calibration_breakdown"] = breakdown(cal, c, d, checks)
        result["check_breakdown"] = breakdown(check, c, d, checks)
    out.mkdir()
    with (out / "decisions.csv").open("x", encoding="utf-8", newline="") as f:
        fields = list(rows[0]) + ["flags", "decision"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flags = (
                reasons(row, params["confidence_min"], params["detail_min"], checks[row["key"]])
                if params
                else ["no_capacity_feasible_threshold"]
            )
            writer.writerow(
                {**row, "flags": "|".join(flags), "decision": "review" if flags else "accept"}
            )
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {k: v for k, v in result.items() if k != "grid"}


def audit_saved(path: Path, out: Path) -> dict:
    """Reanalyse saved decisions without running either recognizer."""
    if out.exists():
        raise FileExistsError(out)
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    params = report["selected"]
    if params is None:
        raise ValueError("no selected diagnostic threshold")
    with (path / "decisions.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["confidence"] = float(row["confidence"])
        row["detail"] = float(row["detail"])
        row["wrong"] = int(row["wrong"])
    checks = consistency(rows)
    result = {
        "status": report["status"],
        "selected": params,
        "empirical_feasible": report["empirical_feasible"],
        "note": "Capacity-only diagnostic when infeasible; flag counts may overlap.",
    }
    for part in ("calibration", "check"):
        group = [r for r in rows if r["partition"] == part]
        c, d = params["confidence_min"], params["detail_min"]
        result[part] = measure(group, c, d, checks)
        result[part + "_breakdown"] = breakdown(group, c, d, checks)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for flag in ("model-dir", "candidate-csv", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.model_dir, args.candidate_csv, args.out), indent=2))


if __name__ == "__main__":
    main()

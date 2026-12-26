"""Compare saved development predictions without running OCR."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from auditmate.gate_b_bidi import text_equal
from auditmate.gate_b_candidate import load_dev
from auditmate.gate_b_routing import read_predictions


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def review_stats(rows: list[dict], flags: dict[str, bool]) -> dict:
    accepted = [r for r in rows if not flags[r["key"]]]
    reviewed = [r for r in rows if flags[r["key"]]]
    wrong = sum(int(r["wrong"]) for r in accepted)
    correct_reviewed = sum(not int(r["wrong"]) for r in reviewed)
    return {
        "n": len(rows),
        "accepted": len(accepted),
        "reviewed": len(reviewed),
        "review_fraction": len(reviewed) / len(rows) if rows else None,
        "false_accepts": wrong,
        "silent_error_rate": wrong / len(accepted) if accepted else None,
        "silent_errors_per_1000_accepted": 1000 * wrong / len(accepted) if accepted else None,
        "false_rejections": correct_reviewed,
        "within_review_budget": len(reviewed) <= 0.2 * len(rows),
    }


def compare(root: Path, names_path: Path, candidate: Path, review: Path) -> dict:
    dev = {e["key"]: e for e in load_dev(root)}
    saved = read_predictions(candidate)
    decisions_list = read_rows(review)
    decisions = {r["key"]: r for r in decisions_list}
    if (
        len(decisions) != len(decisions_list)
        or saved.keys() != dev.keys()
        or decisions.keys() != dev.keys()
    ):
        raise ValueError("candidate, review and development keys must match uniquely")
    for key, e in dev.items():
        if any(
            r[key]["label"] != e["label"] or r[key]["kind"] != e["kind"] for r in (saved, decisions)
        ):
            raise ValueError("candidate/review label or kind mismatch")
        if saved[key]["routed"] != decisions[key]["prediction"]:
            raise ValueError("review predictions differ from candidate")
    names = {key: e for key, e in dev.items() if e["kind"] == "name"}
    predictions = {}
    for r in read_rows(names_path):
        pair = (r["key"], r["engine"])
        if pair in predictions or r["key"] not in names or r["engine"] not in {"easyocr", "surya"}:
            raise ValueError("invalid or duplicate name prediction")
        if r["label"] != names[r["key"]]["label"]:
            raise ValueError("name label mismatch")
        predictions[pair] = r
    if set(predictions) != {(key, engine) for key in names for engine in ("easyocr", "surya")}:
        raise ValueError("name predictions incomplete")

    strategies = {}
    for engine in ("paddle", "easyocr", "surya"):
        counts = Counter()
        for key, e in dev.items():
            pred = saved[key]["routed"]
            if key in names and engine != "paddle":
                pred = predictions[key, engine]["prediction"]
            counts[e["kind"], "n"] += 1
            counts[e["kind"], "correct"] += text_equal(pred, e["label"])
        kinds = {kind for kind, _ in counts}
        strategies[engine] = {
            "by_kind": {
                k: {
                    "n": counts[k, "n"],
                    "correct": counts[k, "correct"],
                    "exact": counts[k, "correct"] / counts[k, "n"],
                }
                for k in sorted(kinds)
            },
            "overall_exact": sum(counts[k, "correct"] for k in kinds) / len(dev),
        }

    paired = Counter()
    for key, e in names.items():
        paddle = text_equal(saved[key]["routed"], e["label"])
        surya = text_equal(predictions[key, "surya"]["prediction"], e["label"])
        paired[f"paddle_{int(paddle)}_surya_{int(surya)}"] += 1

    baseline_flags = {key: r["decision"] == "review" for key, r in decisions.items()}
    hybrid = []
    scores = {}
    for key, r in decisions.items():
        row = dict(r)
        if key in names:
            p = predictions[key, "surya"]
            row["wrong"] = int(not text_equal(p["prediction"], row["label"]))
            try:
                score = float(p["confidence"])
            except (ValueError, TypeError):
                score = float("nan")
            scores[key] = score
        hybrid.append(row)

    def flags(threshold: float) -> dict[str, bool]:
        result = dict(baseline_flags)
        for key, score in scores.items():
            pred = predictions[key, "surya"]["prediction"]
            result[key] = (
                not math.isfinite(score)
                or not 0 <= score <= 1
                or score < threshold
                or not pred.strip()
            )
        return result

    cal = [r for r in hybrid if r["partition"] == "calibration"]
    grid = [(t, review_stats(cal, flags(t))) for t in (0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]
    feasible = [(t, m) for t, m in grid if m["accepted"] and m["review_fraction"] <= 0.2]
    selected = (
        min(feasible, key=lambda x: (x[1]["silent_error_rate"], x[1]["review_fraction"]))[0]
        if feasible
        else None
    )
    review_results = {}
    for part in ("calibration", "check"):
        rows = [r for r in hybrid if r["partition"] == part]
        original = [decisions[r["key"]] for r in rows]
        review_results[part] = {
            "paddle": review_stats(original, baseline_flags),
            "surya": review_stats(rows, flags(selected)) if selected is not None else None,
        }
        review_results[part]["names"] = {
            "paddle": review_stats([r for r in original if r["kind"] == "name"], baseline_flags),
            "surya": review_stats([r for r in rows if r["kind"] == "name"], flags(selected))
            if selected is not None
            else None,
        }
    latency = {}
    for engine in ("easyocr", "surya"):
        calls = [float(predictions[key, engine]["seconds"]) * 1000 for key in names]
        values = sorted(calls[1:])
        latency[engine] = {
            "all_call_mean_ms": sum(calls) / len(calls),
            "warm_mean_ms": sum(values) / len(values),
            "p95_ms": values[(95 * len(values) + 99) // 100 - 1],
        }
        fraction = len(names) / len(dev)
        estimate = (1 - fraction) * 22.90052506383677 + fraction * latency[engine]["warm_mean_ms"]
        latency[engine]["estimated_router_mean_ms"] = estimate
        latency[engine]["within_historical_500ms_budget"] = estimate <= 500
    return {
        "split": "train/dev",
        "strategies": strategies,
        "paired_paddle_surya": dict(paired),
        "review": review_results,
        "surya_name_threshold": selected,
        "calibration_grid": [{"threshold": t, **m} for t, m in grid],
        "latency_names": latency,
        "notes": [
            "Non-name decisions are unchanged; Surya token scores are uncalibrated.",
            "Threshold selected on calibration only; check is not independent validation.",
            "Warm time excludes first call. Router estimate uses prior 22.9 ms routed mean "
            "for non-name fields; no full router benchmark.",
            "Gate B remains unaccepted.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for flag in ("names", "candidate", "review", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.root, args.names, args.candidate, args.review)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

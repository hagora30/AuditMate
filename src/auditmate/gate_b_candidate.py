"""Evaluate the revised Gate B candidate on training-derived development data only."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from auditmate.gate_b_bidi import LogicalPaddleRecognizer, comparison_output, text_equal
from auditmate.gate_b_full import split_counts
from auditmate.gate_b_pilot import score_prediction
from auditmate.gate_b_routing import read_predictions

TUNED = frozenset({"amount", "date", "currency", "name"})
TEXT = frozenset({"currency", "name"})


def candidate_route(kind: str) -> str:
    """Use the tuned checkpoint for supported kinds, defaulting to pretrained."""
    return "full" if kind in TUNED else "pretrained"


def output_text(kind: str, model: str, raw: str, public: str) -> str:
    """Apply checkpoint contracts only to text; preserve public numeric outputs."""
    return comparison_output(model=model, decoder=raw, public=public) if kind in TEXT else public


def load_dev(root: Path) -> list[dict]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    return [e for e in manifest["entries"] if e["subset"] == "dev"]


def quality_features(image) -> dict:
    from PIL import ImageChops, ImageFilter, ImageStat

    gray = image.convert("L")
    residual = ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1)))
    return {"contrast": ImageStat.Stat(gray).stddev[0], "detail": ImageStat.Stat(residual).mean[0]}


def review_curve(rows: list[dict]) -> list[dict]:
    """Exploratory fixed thresholds; wrong labels are used only to score flags."""
    curve = []
    for threshold in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        flagged = [r for r in rows if r["detail"] < threshold]
        accepted = [r for r in rows if r["detail"] >= threshold]
        wrong = sum(r["wrong"] for r in accepted)
        curve.append(
            {
                "detail_below": threshold,
                "flagged": len(flagged),
                "caught": sum(r["wrong"] for r in flagged),
                "accepted": len(accepted),
                "silent_wrong": wrong,
                "review_fraction": len(flagged) / len(rows),
                "accepted_error_rate": wrong / len(accepted) if accepted else None,
            }
        )
    return curve


def evaluate(root: Path, model_dir: Path, baseline: Path, tuned: Path, out: Path) -> dict:
    from PIL import Image

    if out.exists():
        raise FileExistsError(out)
    dev = load_dev(root)
    a, b = read_predictions(baseline), read_predictions(tuned)
    keys = {e["key"] for e in dev}
    if a.keys() != keys or b.keys() != keys:
        raise ValueError("prediction keys differ from dev")
    for e in dev:
        if any(
            r[e["key"]]["label"] != e["label"] or r[e["key"]]["kind"] != e["kind"] for r in (a, b)
        ):
            raise ValueError("label or kind mismatch")
    models = {"pretrained": LogicalPaddleRecognizer(), "full": LogicalPaddleRecognizer(model_dir)}
    with Image.open(root / dev[0]["path"]) as image:
        for model in models.values():
            model.recognize_both(image)
    counts = {s: Counter() for s in ("pretrained", "full", "routed")}
    times = {s: [] for s in counts}
    quality, predictions = [], []
    replay_differences = Counter()
    for e in dev:
        key, kind = e["key"], e["kind"]
        with Image.open(root / e["path"]) as image:
            outputs, elapsed = {}, {}
            # Alternate model order across crops to reduce timing order effects.
            order = ("pretrained", "full") if len(predictions) % 2 == 0 else ("full", "pretrained")
            for name in order:
                start = time.perf_counter()
                raw, public = models[name].recognize_both(image)
                outputs[name] = output_text(kind, name, raw, public)
                elapsed[name] = time.perf_counter() - start
                saved = (a if name == "pretrained" else b)[key]["prediction"]
                if public.split() != saved.split():
                    replay_differences[name] += 1
            start = time.perf_counter()
            selected = candidate_route(kind)
            routed = outputs[selected]
            dispatch = time.perf_counter() - start
            outputs["routed"] = routed
            elapsed["routed"] = elapsed[selected] + dispatch
            for name in counts:
                counts[name][(kind, "n")] += 1
                counts[name][(kind, "correct")] += int(text_equal(outputs[name], e["label"]))
                times[name].append(elapsed[name])
            predictions.append({"key": key, "kind": kind, "label": e["label"], **outputs})
            if kind == "amount":
                quality.append(
                    {
                        "key": key,
                        "transaction_id": e["transaction_id"],
                        **quality_features(image),
                        "wrong": int(not score_prediction(e["label"], routed)["numeric_exact"]),
                    }
                )
    metrics = {}
    for name, c in counts.items():
        metrics[name] = {}
        for kind in sorted({e["kind"] for e in dev}):
            n = c[(kind, "n")]
            metrics[name][kind] = {
                "n": n,
                "correct": c[(kind, "correct")],
                "exact": c[(kind, "correct")] / n,
            }
        metrics[name]["overall"] = sum(v for (_, m), v in c.items() if m == "correct") / len(dev)
    latency = {}
    for name, values in times.items():
        ordered = sorted(values)
        latency[name] = {
            "mean_ms": 1000 * sum(values) / len(values),
            "p95_ms": 1000 * ordered[(95 * len(values) + 99) // 100 - 1],
        }
    report = {
        "split": "train/dev",
        "metrics": metrics,
        "latency": latency,
        "routing_overhead_ms": latency["routed"]["mean_ms"]
        - sum(
            times["full"][i] if candidate_route(e["kind"]) == "full" else times["pretrained"][i]
            for i, e in enumerate(dev)
        )
        * 1000
        / len(dev),
        "public_replay_differences": dict(replay_differences),
        "amount_errors": sum(r["wrong"] for r in quality),
        "quality_review_curve": review_curve(quality),
        "timing_scope": (
            "single warm pass; shared inference timings plus measured dispatch; "
            "excludes I/O and initialization"
        ),
        "status": "development only; no Gate B acceptance",
    }
    out.mkdir()
    for filename, rows in (("predictions.csv", predictions), ("amount_quality.csv", quality)):
        with (out / filename).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for flag in ("model-dir", "baseline", "tuned", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.root, args.model_dir, args.baseline, args.tuned, args.out), indent=2
        )
    )


if __name__ == "__main__":
    main()

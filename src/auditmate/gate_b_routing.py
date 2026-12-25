"""Development-only evaluation of a proposed two-recognizer router."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import time
from collections import Counter
from pathlib import Path

from auditmate.gate_b_full import split_counts
from auditmate.gate_b_pilot import score_prediction
from auditmate.ocr_metrics import fold_text

TUNED_KINDS = frozenset({"amount", "date"})
KINDS = frozenset({"amount", "date", "id", "currency", "name"})


def route(kind: str) -> str:
    """Route using the known field kind; unknown kinds fall back to pretrained."""
    return "full" if kind in TUNED_KINDS else "pretrained"


def read_predictions(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {r["key"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate prediction keys")
    return result


def compare(root: Path, baseline: Path, tuned: Path) -> dict:
    """Compare saved predictions against the train-derived dev manifest."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    dev = {e["key"]: e for e in manifest["entries"] if e["subset"] == "dev"}
    a, b = read_predictions(baseline), read_predictions(tuned)
    if a.keys() != dev.keys() or b.keys() != dev.keys():
        raise ValueError("prediction keys differ from dev manifest")
    counts = {s: Counter() for s in ("pretrained", "full", "routed")}
    errors, regressions = [], []
    for key, e in dev.items():
        kind = e["kind"]
        if kind not in KINDS or any(
            r["label"] != e["label"] or r["kind"] != kind for r in (a[key], b[key])
        ):
            raise ValueError("kind or label mismatch")
        selected = b[key] if route(kind) == "full" else a[key]
        for name, row in (("pretrained", a[key]), ("full", b[key]), ("routed", selected)):
            counts[name][(kind, "n")] += 1
            counts[name][(kind, "folded")] += int(
                fold_text(row["prediction"]) == fold_text(e["label"])
            )
            if kind == "amount":
                counts[name][(kind, "numeric")] += score_prediction(e["label"], row["prediction"])[
                    "numeric_exact"
                ]
        if (
            kind == "amount"
            and not score_prediction(e["label"], b[key]["prediction"])["numeric_exact"]
        ):
            truth, pred = fold_text(e["label"]), fold_text(b[key]["prediction"])
            ops = [
                {"op": op, "reference": truth[i:j], "prediction": pred[k:end]}
                for op, i, j, k, end in difflib.SequenceMatcher(
                    None, truth, pred, autojunk=False
                ).get_opcodes()
                if op != "equal"
            ]
            errors.append(
                {
                    "key": key,
                    "image": e["path"],
                    "label": e["label"],
                    "prediction": b[key]["prediction"],
                    "edits": ops,
                }
            )
        if (
            kind in {"currency", "name"}
            and a[key]["folded_exact"] == "1"
            and b[key]["folded_exact"] == "0"
        ):
            regressions.append(
                {
                    "key": key,
                    "kind": kind,
                    "label": e["label"],
                    "pretrained": a[key]["prediction"],
                    "full": b[key]["prediction"],
                }
            )
    metrics = {}
    for name, c in counts.items():
        metrics[name] = {}
        for kind in sorted(KINDS):
            n = c[(kind, "n")]
            if n:
                metrics[name][kind] = {
                    "n": n,
                    "folded_correct": c[(kind, "folded")],
                    "folded_exact": c[(kind, "folded")] / n,
                }
                if kind == "amount":
                    metrics[name][kind]["numeric_exact"] = c[(kind, "numeric")] / n
        total = sum(c[(k, "n")] for k in KINDS)
        metrics[name]["overall_folded_exact"] = sum(c[(k, "folded")] for k in KINDS) / total
    return {
        "split": "train/dev",
        "metrics": metrics,
        "amount_errors": errors,
        "regressions": regressions,
    }


def benchmark(root: Path, model_dir: Path, repeats: int = 2) -> dict:
    """Time actual CPU recognition and dispatch on dev crops, excluding image I/O."""
    from paddleocr import TextRecognition
    from PIL import Image

    from auditmate.ocr_engines import PaddleOCRLineRecognizer

    if repeats < 1:
        raise ValueError("repeats must be positive")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    dev = [e for e in manifest["entries"] if e["subset"] == "dev"]
    models = {"pretrained": PaddleOCRLineRecognizer(), "full": PaddleOCRLineRecognizer()}
    models["full"]._model = TextRecognition(
        model_name=models["full"].model_name, model_dir=str(model_dir), device="cpu"
    )
    with Image.open(root / dev[0]["path"]) as image:
        for model in models.values():
            model.recognize(image)
    times = {"pretrained": [], "routed": []}
    for repeat in range(repeats):
        for e in dev:
            with Image.open(root / e["path"]) as source:
                image = source.copy()
            # Alternate order to reduce systematic warm-up bias.
            for mode in ("pretrained", "routed") if repeat % 2 == 0 else ("routed", "pretrained"):
                start = time.perf_counter()
                model = models["pretrained" if mode == "pretrained" else route(e["kind"])]
                model.recognize(image)
                times[mode].append(time.perf_counter() - start)

    def stats(values: list[float]) -> dict:
        ordered = sorted(values)
        return {
            "mean_ms": 1000 * sum(values) / len(values),
            "p95_ms": 1000 * ordered[min(len(values) - 1, (95 * len(values) + 99) // 100 - 1)],
        }

    return {
        "repeats": repeats,
        "fields_per_repeat": len(dev),
        "scope": "warm CPU inference and dispatch; excludes image loading and model initialization",
        **{k: stats(v) for k, v in times.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = compare(args.root, args.baseline, args.tuned)
    if args.model_dir:
        report["latency"] = benchmark(args.root, args.model_dir)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"amount_errors", "regressions"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()

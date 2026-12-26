"""Prepare an Arabic-Indic amount pilot from the train-only Gate B export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

from auditmate.field_canon import canonical_match
from auditmate.ocr_metrics import edit_distance, fold_text


def prepare_pilot(source: Path, out: Path, count: int = 1000, seed: int = 2026) -> dict:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("pilot requires a train-only export")
    entries = [
        e
        for e in manifest["entries"]
        if e["kind"] == "amount" and any("٠" <= c <= "٩" for c in e["label"])
    ]
    fit = [e for e in entries if e["subset"] == "fit"]
    dev = [e for e in entries if e["subset"] == "dev"]
    if count < 1 or count > len(fit) or not dev:
        raise ValueError("insufficient fitting or development crops")
    if {e["transaction_id"] for e in fit} & {e["transaction_id"] for e in dev}:
        raise ValueError("transaction leakage")
    fit.sort(key=lambda e: hashlib.sha256(f"{seed}:{e['key']}".encode()).digest())
    chosen = {"fit": fit[:count], "dev": sorted(dev, key=lambda e: e["key"])}
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for subset, rows in chosen.items():
        (out / subset).mkdir()
        with (out / f"{subset}.txt").open("w", encoding="utf-8", newline="\n") as labels:
            for e in rows:
                if any(c in e["label"] for c in "\t\r\n"):
                    raise ValueError("invalid label delimiter")
                rel = f"{subset}/{Path(e['path']).name}"
                shutil.copyfile(source / e["path"], out / rel)
                labels.write(f"{rel}\t{e['label']}\n")
                records.append({**e, "path": rel})
    result = {
        "version": 1,
        "source_split": "train",
        "seed": seed,
        "counts": {k: len(v) for k, v in chosen.items()},
        "entries": records,
    }
    (out / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return result


def score_prediction(label: str, prediction: str) -> dict:
    """Score printed amounts using strict surface and existing numeric contracts."""
    from auditmate.field_canon import parse_amount

    truth = fold_text(label)
    predicted = fold_text(prediction)
    value = parse_amount(label)
    numeric = value is not None and canonical_match("total", prediction, str(value), label)[0]
    # Diagnostic only: a trailing Arabic comma before two digits may be a decimal.
    # Do not use this interpretation for automatic acceptance without validation.
    comma_decimal = re.sub(r"\u060c(?=\d{2}$)", ".", predicted)
    diagnostic = value is not None and parse_amount(comma_decimal) == value
    return {
        "folded_exact": int(truth == predicted),
        "numeric_exact": int(numeric),
        "comma_decimal_diagnostic": int(diagnostic),
        "edits": edit_distance(truth, predicted),
        "characters": len(truth),
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no scored rows")
    return {
        "items": len(rows),
        "folded_exact": sum(r["folded_exact"] for r in rows) / len(rows),
        "numeric_exact": sum(r["numeric_exact"] for r in rows) / len(rows),
        "comma_decimal_diagnostic": sum(r["comma_decimal_diagnostic"] for r in rows) / len(rows),
        "cer": sum(r["edits"] for r in rows) / sum(r["characters"] for r in rows),
    }


def evaluate_model(root: Path, *, output: str, model_dir: Path | None = None) -> dict:
    """Measure a recognizer on pilot dev crops using the same inference and scoring path."""
    from PIL import Image

    from auditmate.ocr_engines import PaddleOCRLineRecognizer

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = [e for e in manifest["entries"] if e["subset"] == "dev"]
    if not rows:
        raise ValueError("no development crops")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", output):
        raise ValueError("output must be a simple filename prefix")
    csv_path, json_path = root / f"{output}_dev.csv", root / f"{output}_dev.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError(f"results already exist for {output}")
    recognizer = PaddleOCRLineRecognizer()
    if model_dir is not None:
        from paddleocr import TextRecognition

        # Keep the official name: PaddleX applies Arabic output handling by model name.
        recognizer._model = TextRecognition(
            model_name=recognizer.model_name, model_dir=str(model_dir), device="cpu"
        )
    # Exclude model initialization from measured inference latency.
    with Image.open(root / rows[0]["path"]) as image:
        recognizer.recognize(image)
    results = []
    for row in rows:
        with Image.open(root / row["path"]) as image:
            start = time.perf_counter()
            prediction = recognizer.recognize(image)
            elapsed = time.perf_counter() - start
        results.append(
            {
                "key": row["key"],
                "label": row["label"],
                "prediction": prediction,
                **score_prediction(row["label"], prediction),
                "seconds": elapsed,
            }
        )
    summary = {
        "model": str(model_dir) if model_dir else "arabic_PP-OCRv5_mobile_rec",
        "split": "train/dev",
        **summarize(results),
        "mean_ms": 1000 * sum(r["seconds"] for r in results) / len(results),
        "note": "Warm inference; folded CER normalizes digit scripts and Arabic separators.",
    }
    with csv_path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with json_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def evaluate_baseline(root: Path) -> dict:
    return evaluate_model(root, output="baseline")


def rescore_baseline(root: Path) -> dict:
    """Rescore saved predictions without rerunning inference; retain original evidence."""
    with (root / "baseline_dev.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return summarize([score_prediction(r["label"], r["prediction"]) for r in rows])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluate", action="store_true", help="score dev crops in source")
    parser.add_argument("--model-dir", type=Path, help="exported Paddle inference directory")
    parser.add_argument("--label", default="baseline", help="result filename prefix")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.evaluate:
        if args.out:
            parser.error("--out is only for preparing crops")
        print(json.dumps(evaluate_model(args.source, output=args.label, model_dir=args.model_dir)))
    else:
        if not args.out or args.model_dir:
            parser.error("preparation requires --out and does not accept --model-dir")
        result = prepare_pilot(args.source, args.out, args.count, args.seed)
        print(json.dumps(result["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

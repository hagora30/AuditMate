"""Analyze pilot errors and prepare a train-only, mixed-field PaddleOCR experiment."""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from auditmate.gate_b_pilot import score_prediction
from auditmate.ocr_metrics import edit_distance, fold_text


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_counts(entries: list[dict]) -> dict:
    keys = [e["key"] for e in entries]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate crop keys")
    if any(e["subset"] not in {"fit", "dev"} or not e["transaction_id"] for e in entries):
        raise ValueError("invalid subset or missing transaction ID")
    ids = {s: {e["transaction_id"] for e in entries if e["subset"] == s} for s in ("fit", "dev")}
    if not all(ids.values()) or ids["fit"] & ids["dev"]:
        raise ValueError("empty split or transaction leakage")
    return {s: len(v) for s, v in ids.items()}


def analyze(pilot: Path) -> list[dict]:
    """Classify observed edits; image quality and label validity require human review."""
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    split_counts(manifest["entries"])
    by_key = {e["key"]: e for e in manifest["entries"] if e["subset"] == "dev"}
    with (pilot / "finetuned_dev.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(by_key) or {r["key"] for r in rows} != by_key.keys():
        raise ValueError("prediction keys differ from development manifest")
    errors = []
    for row in rows:
        entry = by_key[row["key"]]
        if row["label"] != entry["label"]:
            raise ValueError("label mismatch")
        truth, pred = fold_text(row["label"]), fold_text(row["prediction"])
        if score_prediction(row["label"], row["prediction"])["numeric_exact"]:
            continue
        ops = [
            op
            for op in difflib.SequenceMatcher(None, truth, pred, autojunk=False).get_opcodes()
            if op[0] != "equal"
        ]

        # Printed amounts in this dataset use two decimal places. A single final
        # fractional digit is numerically equivalent only when the missing digit is zero.
        def amount_surface(s: str) -> str:
            return s.replace(",", "")

        t, p = amount_surface(truth), amount_surface(pred)
        if "." in t and "." in p and len(p.rsplit(".", 1)[-1]) == 1 and p + "0" == t:
            category = "equivalent_short_fraction"
        elif "." in t and "." not in p and t.replace(".", "") == p:
            category = "missing_decimal_separator"
        elif "." in t and "." not in p and t.replace(".", "0") == p:
            category = "decimal_separator_as_zero"
        elif (
            truth.replace(",", "").replace(".", "").isdigit()
            and pred.replace(",", "").replace(".", "").isdigit()
        ):
            td = "".join(c for c in truth if c.isdigit())
            pd = "".join(c for c in pred if c.isdigit())
            if td == pd:
                category = "separator"
            elif len(pd) < 0.6 * len(td):
                category = "mixed_or_unreadable"
            elif len(pd) < len(td):
                category = "missing_digits"
            elif len(pd) > len(td):
                category = "extra_digits"
            else:
                category = "digit_confusion_or_substitution"
        else:
            category = "mixed_or_unreadable"
        errors.append(
            {
                "key": row["key"],
                "transaction_id": entry["transaction_id"],
                "image": entry["path"],
                "label": row["label"],
                "prediction": row["prediction"],
                "category": category,
                "edits": [
                    {"operation": op, "reference": truth[a:b], "prediction": pred[c:d]}
                    for op, a, b, c, d in ops
                ],
            }
        )
    return errors


def prepare_full(source: Path, out: Path) -> dict:
    """Copy all representable short training crops; never truncate labels or move dev to fit.

    The official Arabic configuration has max_text_length=25. The notebook also
    checks the exact upstream dictionary before training.
    """
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only export")
    entries = manifest["entries"]
    transactions = split_counts(entries)
    skipped = Counter()
    selected = []
    for e in entries:
        label = e["label"]
        if not label or any(c in label for c in "\t\r\n"):
            skipped[(e["subset"], "invalid_label")] += 1
        elif len(label) > 25:
            skipped[(e["subset"], "over_25_chars")] += 1
        else:
            selected.append(e)
    # Repeated templates can produce identical images in different transactions.
    # Keep dev intact and exclude matching fit images before training.
    dev_hashes = {digest(source / e["path"]) for e in selected if e["subset"] == "dev"}
    retained = []
    for e in selected:
        if e["subset"] == "fit" and digest(source / e["path"]) in dev_hashes:
            skipped[("fit", "image_identical_to_dev")] += 1
        else:
            retained.append(e)
    selected = retained
    split_counts(selected)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for subset in ("fit", "dev"):
        (out / subset).mkdir()
        with (out / f"{subset}.txt").open("w", encoding="utf-8", newline="\n") as labels:
            for e in sorted((e for e in selected if e["subset"] == subset), key=lambda x: x["key"]):
                rel = f"{subset}/{hashlib.sha256(e['key'].encode()).hexdigest()}.png"
                shutil.copyfile(source / e["path"], out / rel)
                labels.write(f"{rel}\t{e['label']}\n")
                records.append({**e, "path": rel})
    result = {
        "version": 1,
        "source_split": "train",
        "source_manifest_sha256": digest(source / "manifest.json"),
        "transactions_by_subset": transactions,
        "counts": dict(Counter(e["subset"] for e in records)),
        "counts_by_kind": dict(Counter(f"{e['subset']}:{e['kind']}" for e in records)),
        "excluded": {f"{s}:{reason}": n for (s, reason), n in sorted(skipped.items())},
        "entries": records,
    }
    (out / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return result


def package(root: Path, archive: Path) -> None:
    """Package only training lists, manifest and their referenced images."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "fit.txt", "dev.txt"):
            z.write(root / name, name)
        for e in manifest["entries"]:
            z.write(root / e["path"], e["path"])


def evaluate_dev(root: Path, output: str, model_dir: Path | None = None) -> dict:
    """Evaluate only train-derived dev crops, reporting each kind separately."""
    import time

    from PIL import Image

    from auditmate.ocr_engines import PaddleOCRLineRecognizer

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    if not output.replace("_", "").isalnum():
        raise ValueError("invalid output label")
    csv_path, json_path = root / f"{output}_dev.csv", root / f"{output}_dev.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError(output)
    recognizer = PaddleOCRLineRecognizer()
    if model_dir is not None:
        from paddleocr import TextRecognition

        recognizer._model = TextRecognition(
            model_name=recognizer.model_name, model_dir=str(model_dir), device="cpu"
        )
    rows = [e for e in manifest["entries"] if e["subset"] == "dev"]
    with Image.open(root / rows[0]["path"]) as image:
        recognizer.recognize(image)
    results = []
    for e in rows:
        with Image.open(root / e["path"]) as image:
            start = time.perf_counter()
            prediction = recognizer.recognize(image)
            seconds = time.perf_counter() - start
        truth, pred = fold_text(e["label"]), fold_text(prediction)
        numeric = (
            score_prediction(e["label"], prediction)["numeric_exact"]
            if e["kind"] == "amount"
            else ""
        )
        results.append(
            {
                "key": e["key"],
                "transaction_id": e["transaction_id"],
                "kind": e["kind"],
                "label": e["label"],
                "prediction": prediction,
                "folded_exact": int(truth == pred),
                "numeric_exact": numeric,
                "edits": edit_distance(truth, pred),
                "characters": len(truth),
                "seconds": seconds,
            }
        )
    metrics = {}
    for kind in sorted({r["kind"] for r in results}):
        group = [r for r in results if r["kind"] == kind]
        metrics[kind] = {
            "items": len(group),
            "folded_exact": sum(r["folded_exact"] for r in group) / len(group),
            "cer": sum(r["edits"] for r in group) / sum(r["characters"] for r in group),
            "mean_ms": 1000 * sum(r["seconds"] for r in group) / len(group),
        }
        if kind == "amount":
            metrics[kind]["numeric_exact"] = sum(r["numeric_exact"] for r in group) / len(group)
    with csv_path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with json_path.open("x", encoding="utf-8") as f:
        json.dump(
            {
                "split": "train/dev",
                "model": str(model_dir) if model_dir else "pretrained",
                "by_kind": metrics,
            },
            f,
            indent=2,
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("pilot", type=Path)
    a.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prepare")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--zip", type=Path, required=True)
    v = sub.add_parser("evaluate")
    v.add_argument("root", type=Path)
    v.add_argument("--label", required=True)
    v.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if args.command == "analyze":
        errors = analyze(args.pilot)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)
        print(dict(Counter(e["category"] for e in errors)))
    elif args.command == "evaluate":
        print(json.dumps(evaluate_dev(args.root, args.label, args.model_dir), indent=2))
    else:
        result = prepare_full(args.source, args.out)
        package(args.out, args.zip)
        print({k: v for k, v in result.items() if k != "entries"})


if __name__ == "__main__":
    main()

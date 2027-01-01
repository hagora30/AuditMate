"""Experimental PaddleX decoder access and conservative logical text comparison.

PaddleX's Arabic predictor applies bidi get_display to CTC output. This adapter
captures the decoder output before that display-only transformation. It never
uses a reference label to choose a prediction or reverses arbitrary strings.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

from auditmate.ocr_metrics import fold_text


def logical_text(text: str) -> str:
    """Normalize Unicode and existing OCR folds while preserving logical order."""
    return fold_text(unicodedata.normalize("NFC", text))


def text_equal(prediction: str, reference: str) -> bool:
    return logical_text(prediction) == logical_text(reference)


def comparison_output(*, model: str, decoder: str, public: str) -> str:
    """Use the output contract of each checkpoint, without consulting ground truth.

    The pretrained Arabic model uses PaddleX display conversion; our fine-tune
    was trained on logical labels. Apply this only to text fields in the pilot.
    """
    if model == "pretrained":
        return public
    if model == "full":
        return decoder
    raise ValueError("unknown checkpoint output contract")


def numeric_decoder_output(decoder: str) -> str:
    """Keep CTC logical order for numeric dates and identifiers before display conversion."""
    return decoder


class DecoderCapture:
    """Capture CTC text from a single predictor without changing its output."""

    def __init__(self, post_op):
        self.post_op = post_op
        self.last: list[str] = []
        self.scores: list[float] = []

    def __call__(self, *args, **kwargs):
        result = self.post_op(*args, **kwargs)
        self.last = list(result[0])
        self.scores = list(result[1])
        return result


class LogicalPaddleRecognizer:
    """Experimental adapter for the installed PaddleX Arabic runner.

    Uses a private PaddleX hook: fail closed if its interface changes. Instances
    are intended for serial inference, not concurrent calls.
    """

    def __init__(self, model_dir=None):
        from paddleocr import TextRecognition

        kwargs = {"model_name": "arabic_PP-OCRv5_mobile_rec", "device": "cpu"}
        if model_dir is not None:
            kwargs["model_dir"] = str(model_dir)
        self.model = TextRecognition(**kwargs)
        predictor = self.model.paddlex_predictor
        self.capture = DecoderCapture(predictor.post_op)
        predictor.post_op = self.capture

    def recognize_both(self, image) -> tuple[str, str]:
        raw, public, _ = self.recognize_scored(image)
        return raw, public

    def recognize_scored(self, image) -> tuple[str, str, float]:
        import numpy as np

        gray = np.array(image.convert("L"))
        self.capture.last = []
        self.capture.scores = []
        results = list(self.model.predict(input=np.stack([gray] * 3, axis=-1), batch_size=1))
        if len(results) != 1 or len(self.capture.last) != 1 or len(self.capture.scores) != 1:
            raise RuntimeError("PaddleX decoder interface changed")
        return self.capture.last[0], str(results[0]["rec_text"]), float(self.capture.scores[0])


def evaluate(root: Path, model_dir: Path, baseline_csv: Path, full_csv: Path, out: Path) -> dict:
    """Compare decoder and public outputs on train/dev only; write a new report."""
    from PIL import Image, ImageFilter, ImageStat

    from auditmate.gate_b_full import split_counts
    from auditmate.gate_b_pilot import score_prediction
    from auditmate.gate_b_routing import read_predictions, route

    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_split"] != "train":
        raise ValueError("requires train-only data")
    split_counts(manifest["entries"])
    dev = [e for e in manifest["entries"] if e["subset"] == "dev"]
    base, full = read_predictions(baseline_csv), read_predictions(full_csv)
    keys = {e["key"] for e in dev}
    if base.keys() != keys or full.keys() != keys:
        raise ValueError("prediction keys differ from dev")
    for e in dev:
        if any(
            r[e["key"]]["label"] != e["label"] or r[e["key"]]["kind"] != e["kind"]
            for r in (base, full)
        ):
            raise ValueError("label or kind mismatch")
    models = {"pretrained": LogicalPaddleRecognizer(), "full": LogicalPaddleRecognizer(model_dir)}
    counts = {s: Counter() for s in ("pretrained", "full", "routed")}
    traces, quality = [], []
    differences = Counter()
    for e in dev:
        key, kind = e["key"], e["kind"]
        predictions = {"pretrained": base[key]["prediction"], "full": full[key]["prediction"]}
        if kind in {"name", "currency"}:
            with Image.open(root / e["path"]) as image:
                for name, model in models.items():
                    raw, public = model.recognize_both(image)
                    if public != predictions[name]:
                        differences[name] += 1
                    predictions[name] = comparison_output(model=name, decoder=raw, public=public)
                    traces.append(
                        {
                            "key": key,
                            "kind": kind,
                            "model": name,
                            "label": e["label"],
                            "decoder": raw,
                            "public": public,
                            "saved_public": (base if name == "pretrained" else full)[key][
                                "prediction"
                            ],
                            "normalized": logical_text(raw),
                        }
                    )
        predictions["routed"] = predictions[route(kind)]
        for name, pred in predictions.items():
            counts[name][(kind, "n")] += 1
            counts[name][(kind, "correct")] += int(text_equal(pred, e["label"]))
        if kind == "amount":
            with Image.open(root / e["path"]) as image:
                gray = image.convert("L")
                contrast = ImageStat.Stat(gray).stddev[0]
                # Mean absolute high frequency residual, independent of the label.
                from PIL import ImageChops

                residual = ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1)))
                detail = ImageStat.Stat(residual).mean[0]
            quality.append(
                {
                    "key": key,
                    "transaction_id": e["transaction_id"],
                    "contrast": contrast,
                    "detail": detail,
                    "wrong": int(
                        not score_prediction(e["label"], predictions["routed"])["numeric_exact"]
                    ),
                }
            )
    metrics = {}
    for name, c in counts.items():
        metrics[name] = {
            k: {
                "n": c[(k, "n")],
                "correct": c[(k, "correct")],
                "exact": c[(k, "correct")] / c[(k, "n")],
            }
            for k in sorted({e["kind"] for e in dev})
        }
        metrics[name]["overall"] = sum(
            v for (k, metric), v in c.items() if metric == "correct"
        ) / len(dev)
    out.mkdir()
    with (out / "text_trace.json").open("x", encoding="utf-8") as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)
    with (out / "amount_quality.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(quality[0]))
        writer.writeheader()
        writer.writerows(quality)
    report = {
        "split": "train/dev",
        "metrics": metrics,
        "public_replay_differences": dict(differences),
        "amount_errors": sum(q["wrong"] for q in quality),
        "note": (
            "Pretrained text uses public output; fine-tuned text uses CTC output. "
            "Other fields use saved public output."
        ),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.root, args.model_dir, args.baseline, args.tuned, args.out), indent=2
        )
    )


if __name__ == "__main__":
    main()

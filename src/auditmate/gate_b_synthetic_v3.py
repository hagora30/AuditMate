"""Post-baseline diagnostic replay for dates and IDs. Never modifies prior evaluations."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from auditmate.entity_reference import LinkManifest, Registry
from auditmate.gate_b_bidi import LogicalPaddleRecognizer, numeric_decoder_output
from auditmate.gate_b_reference_policy import TrustedContext, decide
from auditmate.gate_b_synthetic_generator import _correct, _iter_inference_fields
from auditmate.ocr_metrics import normalize_whitespace
from auditmate.synth_ocr_eval import load_splits


def accepted_date(prediction: str, registry: Registry, supplier_id: str | None) -> date | None:
    """Reconstruct the date interpretation used by the unchanged review policy."""
    return registry.resolve_date(prediction, supplier_id)


def calendar_correct(expected: str, parsed: date | None) -> bool:
    return parsed is not None and parsed.isoformat() == expected


def surface_correct(prediction: str, surface: str) -> bool:
    """Transcription exactness retains digit script, punctuation and component order."""
    return normalize_whitespace(unicodedata.normalize("NFC", prediction)) == normalize_whitespace(
        unicodedata.normalize("NFC", surface)
    )


def summarize(rows: list[dict], truth: dict, registry: Registry, links: LinkManifest) -> dict:
    counts = Counter()
    fields = defaultdict(Counter)
    for row in rows:
        expected = truth[row["key"]]
        resolved = None
        if row["kind"] == "name":
            role = "supplier" if row["field"] == "vendor_name" else "customer"
            resolved = registry.match(row["prediction"], role)
        legacy = _correct(expected, row["prediction"], resolved)
        correct = legacy
        if row["kind"] == "date":
            link = links.documents.get(row["doc_id"])
            parsed = accepted_date(row["prediction"], registry, link.supplier_id if link else None)
            correct = calendar_correct(expected["value"], parsed)
            counts["date_fields"] += 1
            counts["date_transcription_correct"] += int(
                surface_correct(row["prediction"], expected["surface"])
            )
            counts["date_calendar_correct"] += int(correct)
        reviewed = row["decision"] == "review"
        counts["fields"] += 1
        counts["reviewed"] += int(reviewed)
        counts["wrong_accepts"] += int(not reviewed and not correct)
        counts["legacy_wrong_accepts"] += int(not reviewed and not legacy)
        counts["false_rejections"] += int(reviewed and correct)
        f = fields[row["field"]]
        f["fields"] += 1
        f["reviewed"] += int(reviewed)
        f["wrong_accepts"] += int(not reviewed and not correct)
        f["false_rejections"] += int(reviewed and correct)
    accepted = counts["fields"] - counts["reviewed"]
    return {
        **counts,
        "accepted": accepted,
        "review_rate": counts["reviewed"] / counts["fields"],
        "silent_error_rate": counts["wrong_accepts"] / accepted if accepted else None,
        "legacy_silent_error_rate": counts["legacy_wrong_accepts"] / accepted if accepted else None,
        "date_transcription_accuracy": counts["date_transcription_correct"] / counts["date_fields"],
        "date_calendar_accuracy": counts["date_calendar_correct"] / counts["date_fields"],
        "by_field": dict(fields),
    }


def evaluate(root: Path, model_dir: Path) -> dict:
    """Replay only numeric dates/IDs lacking saved raw CTC text; preserve all earlier outputs."""
    out = root / "evaluation_v3"
    if out.exists():
        raise FileExistsError(out)
    rows = [
        json.loads(line)
        for line in (root / "evaluation_v2/decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("duplicate v2 keys")
    registry = Registry.model_validate_json((root / "registry.json").read_text(encoding="utf-8"))
    links = LinkManifest.model_validate_json((root / "links.json").read_text(encoding="utf-8"))
    splits = load_splits(root)
    by_key = {r["key"]: r for r in rows}
    if {r["doc_id"] for r in rows} != set(splits):
        raise ValueError("v2 documents differ from corpus")
    fine = LogicalPaddleRecognizer(model_dir)
    pretrained = LogicalPaddleRecognizer()
    out.mkdir()
    raw_count = Counter()
    seen = set()
    with (out / "decoder_trace.jsonl").open("x", encoding="utf-8") as trace:
        for crop in _iter_inference_fields(root, sorted(splits), splits):
            row = by_key[crop.key]
            seen.add(crop.key)
            if crop.kind not in {"date", "id"}:
                continue
            model = pretrained if crop.kind == "id" else fine
            raw, public, confidence = model.recognize_scored(crop.image)
            prediction = normalize_whitespace(numeric_decoder_output(raw))
            raw_count[crop.kind] += 1
            raw_count[crop.kind + "_public_changed"] += int(raw != public)
            trace.write(
                json.dumps(
                    {"key": crop.key, "decoder": raw, "public": public, "confidence": confidence},
                    ensure_ascii=False,
                )
                + "\n"
            )
            row.update(prediction=prediction, confidence=confidence, model_error="")
            link = links.documents.get(crop.doc_id)
            ctx = TrustedContext(
                supplier_id=link.supplier_id if link else None,
                customer_id=link.customer_id if link else None,
                transaction_reference=link.transaction_reference if link else None,
            )
            row["reasons"] = decide(row, {}, registry, ctx)
            row["decision"] = "review" if row["reasons"] else "accept"
    if seen != set(by_key):
        raise ValueError("v2 fields differ from corpus")
    truth = {}
    for line in (root / "evaluator/field_truth.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        truth[item["key"]] = item
    if set(truth) != set(by_key):
        raise ValueError("truth keys differ from decisions")
    old = [
        json.loads(line)
        for line in (root / "evaluation_v2/decisions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    report = {
        "status": "post-baseline development diagnostic; not independent acceptance",
        "v2_calendar_rescore": summarize(old, truth, registry, links),
        "v3_decoder_legacy_scoring": summarize(rows, truth, registry, links),
        "v3_decoder_calendar_scoring": summarize(rows, truth, registry, links),
        "decoder_replay_counts": dict(raw_count),
        "unchanged_fields": "amount, currency and name reuse v2 outputs and decisions",
        "scoring": (
            "date calendar value resolved using existing policy parser; surface exactness separate"
        ),
    }
    with (out / "decisions.jsonl").open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (out / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root, args.model_dir)
    for key in ("v2_calendar_rescore", "v3_decoder_legacy_scoring", "v3_decoder_calendar_scoring"):
        print(
            key,
            {
                k: result[key][k]
                for k in (
                    "reviewed",
                    "wrong_accepts",
                    "silent_error_rate",
                    "date_transcription_accuracy",
                    "date_calendar_accuracy",
                )
            },
        )

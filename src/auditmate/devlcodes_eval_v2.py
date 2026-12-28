"""Train-only sensitivity evaluator for DevLCodes adapter v2."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import get_args

from auditmate.devlcodes_adapter_v2 import ProjectionV2, project_record_v2
from auditmate.devlcodes_eval import expected_types
from auditmate.reconciliation import reconcile
from auditmate.transaction import DiscrepancyType, Tolerances

VERSION = "devlcodes-structured-v2-date-parser-assume-usd-sensitivity"


def evaluate_train(train_jsonl: Path, *, assume_usd: bool) -> dict:
    counts: Counter[str] = Counter()
    typed: dict[str, Counter[str]] = {}
    formats: Counter[str] = Counter()
    with train_jsonl.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("split") != "train":
                raise ValueError("v2 sensitivity is restricted to training data")
            projection: ProjectionV2 = project_record_v2(row, assume_usd=assume_usd)
            formats.update(projection.date_formats_used)
            result = reconcile(projection.documents, Tolerances())
            expected = expected_types(row, Tolerances())
            predicted = {finding.type for finding in result.findings}
            counts["all_cases"] += 1
            if expected is not None and not projection.review_reasons and not result.review:
                counts["exactly_mappable_cases"] += 1
                for kind in expected | predicted:
                    metric = typed.setdefault(kind, Counter())
                    metric["tp"] += int(kind in expected and kind in predicted)
                    metric["fp"] += int(kind in predicted and kind not in expected)
                    metric["fn"] += int(kind in expected and kind not in predicted)
            review = bool(projection.review_reasons or result.review or result.findings)
            counts["review_cases" if review else "auto_approved_cases"] += 1
            counts["adapter_gated_cases"] += int(bool(projection.review_reasons))
            counts["engine_uncertain_cases"] += int(bool(result.review))
            counts["engine_finding_cases"] += int(bool(result.findings))
            has_freight_review = any(
                reason.startswith("unsupported_nonzero_freight")
                for reason in projection.review_reasons
            )
            counts["freight_policy_difference_cases"] += int(has_freight_review)
            counts["source_approved_but_freight_review"] += int(
                has_freight_review and str(row.get("tolerance_verdict", "")).startswith("APPROVED")
            )
            if not review and not str(row.get("tolerance_verdict", "")).startswith("APPROVED"):
                counts["wrong_auto_approvals"] += 1
    total = counts["all_cases"]
    type_metrics = {}
    for kind, metric in sorted(typed.items()):
        tp, fp, fn = metric["tp"], metric["fp"], metric["fn"]
        type_metrics[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    for kind in get_args(DiscrepancyType):
        type_metrics.setdefault(
            kind, {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None}
        )
    return {
        "dataset": "DevLCodes/three-way-matching-dataset train",
        "version": VERSION,
        "status": "training-only sensitivity; assume_usd is an explicit unverified assumption",
        "assume_usd": assume_usd,
        "all_cases": total,
        "exactly_mappable_cases": counts["exactly_mappable_cases"],
        "review_cases": counts["review_cases"],
        "review_rate": counts["review_cases"] / total if total else None,
        "auto_approved_cases": counts["auto_approved_cases"],
        "wrong_auto_approvals": counts["wrong_auto_approvals"],
        "adapter_gated_cases": counts["adapter_gated_cases"],
        "engine_uncertain_cases": counts["engine_uncertain_cases"],
        "engine_finding_cases": counts["engine_finding_cases"],
        "freight_policy_difference_cases": counts["freight_policy_difference_cases"],
        "source_approved_but_freight_review": counts["source_approved_but_freight_review"],
        "parsed_date_formats": dict(formats),
        "typed_metrics_by_type": type_metrics,
        "notes": [
            "The source dollar symbol is not treated as evidence of USD.",
            "No labels or verdicts enter adapter projection or review routing.",
            "AuditMate tolerances and engine code are unchanged.",
            "This report uses training data only and is not independent acceptance evidence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path)
    parser.add_argument("--assume-usd", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_train(args.train_jsonl, assume_usd=args.assume_usd)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

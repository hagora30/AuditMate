"""Train-only evaluator for the frozen DevLCodes structured crosswalk.

Labels are read here, after label-blind projection. Arithmetic and reference
expectations are independently derived from source document values, never from
engine output. Cases with unsupported evidence stay in all-case outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, get_args

from auditmate.devlcodes_adapter import Projection, project_record
from auditmate.reconciliation import Result, reconcile
from auditmate.transaction import DiscrepancyType, Tolerances

CROSSWALK_VERSION = "devlcodes-structured-v1-2026-12-27"
SCENARIO_CROSSWALK = {
    "exact_match": (),
    "short_shipment_properly_billed": (),
    "short_shipment_overbilled": ("qty_invoiced_exceeds_delivered",),
    "over_shipment_billed": ("qty_delivered_exceeds_ordered",),
    "unit_price_hike": ("price_differs_from_po",),
    "unordered_line_item": ("item_not_on_po",),
    "duplicate_invoice": ("duplicate_invoice",),
    "invoice_math_or_tax_error": "observable_arithmetic",
    "wrong_po_or_vendor_mismatch": "observable_references",
}
POLICY_DIFFERENCE_REASON = "unsupported_nonzero_freight"


def _decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _bundle(record: dict[str, Any]) -> dict[str, Any]:
    value = record["ground_truth_json"]
    return json.loads(value, parse_float=Decimal) if isinstance(value, str) else value


def _arithmetic_types(bundle: dict[str, Any], tol: Tolerances) -> set[str]:
    invoice = bundle.get("invoice") or {}
    lines = invoice.get("lines") or []
    totals = [_decimal(line.get("line_total")) for line in lines]
    found: set[str] = set()
    for line in lines:
        qty, price, amount = (
            _decimal(line.get(key)) for key in ("qty", "unit_price", "line_total")
        )
        if qty is not None and price is not None and amount is not None:
            if abs(qty * price - amount) > tol.line_amount:
                found.add("line_total_error")
    subtotal, tax, total = (_decimal(invoice.get(key)) for key in ("subtotal", "tax", "total"))
    allowance = tol.document_sum_per_line * len(lines)
    if all(value is not None for value in totals) and subtotal is not None:
        if abs(sum(totals, Decimal(0)) - subtotal) > allowance:
            found.add("subtotal_error")
    rates = [_decimal(invoice.get("tax_rate")) for _ in lines]
    if (
        all(value is not None for value in totals)
        and tax is not None
        and all(rate is not None for rate in rates)
    ):
        expected_tax = sum(
            (amount * rate for amount, rate in zip(totals, rates, strict=True)), Decimal(0)
        )
        if abs(expected_tax - tax) > allowance:
            found.add("tax_error")
    if subtotal is not None and tax is not None and total is not None:
        if abs(subtotal + tax - total) > allowance:
            found.add("grand_total_error")
    return found


def _reference_types(bundle: dict[str, Any]) -> set[str]:
    po = bundle.get("purchase_order") or {}
    expected_po = str(po.get("po_number") or "").replace("-", "").casefold()
    expected_vendor = str((po.get("vendor") or {}).get("name") or "").strip().casefold()
    found: set[str] = set()
    for role in ("warehouse_receipt", "invoice", "duplicate_invoice"):
        doc = bundle.get(role)
        if not isinstance(doc, dict):
            continue
        observed_po = str(doc.get("po_number") or "").replace("-", "").casefold()
        if expected_po and observed_po and expected_po != observed_po:
            found.add("invalid_po_reference")
        observed_vendor = str((doc.get("vendor") or {}).get("name") or "").strip().casefold()
        if expected_vendor and observed_vendor and expected_vendor != observed_vendor:
            found.add("vendor_mismatch")
    return found


def expected_types(record: dict[str, Any], tol: Tolerances) -> set[str] | None:
    """Evaluator-only crosswalk; None denotes a scenario outside the frozen mapping."""
    mapped = SCENARIO_CROSSWALK.get(record.get("scenario"))
    if mapped is None:
        return None
    if mapped == "observable_arithmetic":
        return _arithmetic_types(_bundle(record), tol)
    if mapped == "observable_references":
        return _reference_types(_bundle(record))
    return set(mapped)


def _result_json(result: Result) -> dict[str, Any]:
    return {
        "status": result.status,
        "findings": [
            {
                "type": item.type,
                "document": item.document,
                "location": item.location,
                "expected": item.expected,
                "actual": item.actual,
            }
            for item in result.findings
        ],
        "links": [
            {"document": link.document, "row": link.row, "po_row": link.po_row, "basis": link.basis}
            for link in result.links
        ],
        "engine_review": result.review,
    }


def _run_engine(projection: Projection) -> Result:
    return reconcile(projection.documents, Tolerances())


def save_engine_baseline(train_jsonl: Path, out: Path) -> dict[str, Any]:
    """Save unchanged engine results before adapter review gates are applied."""
    cases = []
    with train_jsonl.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            projection = project_record(record)
            cases.append(
                {
                    "case_id": record.get("case_id"),
                    "engine": _result_json(_run_engine(projection)),
                    "adapter_gate_reasons_not_applied": list(projection.review_reasons),
                }
            )
    report = {
        "dataset": "DevLCodes/three-way-matching-dataset train",
        "crosswalk_version": CROSSWALK_VERSION,
        "run": "unchanged_engine_baseline_before_adapter_review_gates",
        "cases": len(cases),
        "results": cases,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_train(train_jsonl: Path) -> dict[str, Any]:
    """Evaluate the frozen crosswalk and review gates on train only."""
    rows = [json.loads(line) for line in train_jsonl.open(encoding="utf-8")]
    return _evaluate_records(rows, "train")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_candidate(
    train_jsonl: Path, train_report: Path, baseline: Path, out: Path
) -> dict[str, Any]:
    """Bind code, rules, and development evidence before opening the held-out split."""
    repo = Path(__file__).resolve().parents[2]
    frozen_paths = (
        "src/auditmate/devlcodes_adapter.py",
        "src/auditmate/devlcodes_eval.py",
        "src/auditmate/reconciliation.py",
        "src/auditmate/transaction.py",
        "src/auditmate/annotation.py",
        "docs/reconciliation-benchmark-spec.md",
        "tests/test_devlcodes_adapter.py",
    )
    ids = []
    for line in train_jsonl.open(encoding="utf-8"):
        record = json.loads(line)
        if record.get("split") != "train":
            raise ValueError("freeze requires training rows only")
        ids.append(str(record["case_id"]))
    if len(ids) != 2000 or len(set(ids)) != 2000:
        raise ValueError("freeze requires 2,000 unique training cases")
    config = {
        "candidate": "DevLCodes structured conservative adapter v1",
        "crosswalk_version": CROSSWALK_VERSION,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "train_case_ids": sorted(ids),
        "frozen_files_sha256": {path: _file_sha256(repo / path) for path in frozen_paths},
        "training_report_sha256": _file_sha256(train_report),
        "engine_baseline_sha256": _file_sha256(baseline),
        "tolerances": {
            "line_amount": "0.01",
            "document_sum_per_line": "0.01",
            "unit_price": "0.01",
            "quantity": "0",
        },
        "source_scenario_crosswalk": SCENARIO_CROSSWALK,
        "review_rules": [
            "missing or unparseable currency/date -> review",
            "nonzero or unknown freight -> review",
            "missing warehouse receipt -> review",
            "rejected, unaccepted, or incomplete receipt quantities -> review",
            "engine uncertainty or any finding -> review, never auto-approve",
        ],
        "typed_metrics": (
            "per-case type-presence precision/recall only for mapped scenarios with no adapter "
            "gate and no engine uncertainty"
        ),
        "all_case_metrics": (
            "all cases count toward review rate and wrong auto-approval denominator; unmappable "
            "cases are not discarded"
        ),
        "training_outcome": "zero exactly mappable cases; 100% review on train",
        "held_out_test_status": "not opened; one run only after freeze",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def evaluate_test_once(test_jsonl: Path, freeze_path: Path, out: Path) -> dict[str, Any]:
    """Consume the held-out 500 cases once; the marker is created before reading them."""
    repo = Path(__file__).resolve().parents[2]
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    for rel_path, expected_hash in frozen["frozen_files_sha256"].items():
        if _file_sha256(repo / rel_path) != expected_hash:
            raise RuntimeError(f"frozen file changed: {rel_path}")
    marker = out.with_suffix(out.suffix + ".consumed")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"started_utc": datetime.now(UTC).isoformat()}))
    records = [json.loads(line) for line in test_jsonl.open(encoding="utf-8")]
    if len(records) != 500 or any(row.get("split") != "test" for row in records):
        raise ValueError("one-shot evaluation requires exactly 500 rows, all split=test")
    ids = [str(row["case_id"]) for row in records]
    if len(set(ids)) != 500 or set(ids) & set(frozen["train_case_ids"]):
        raise ValueError("test IDs are duplicated or overlap training IDs")
    result = _evaluate_records(records, "test")
    result["test_input_sha256"] = _file_sha256(test_jsonl)
    result["freeze_sha256"] = _file_sha256(freeze_path)
    result["one_shot_consumed"] = True
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _evaluate_records(records: list[dict[str, Any]], split: str) -> dict[str, Any]:
    typed: dict[str, Counter[str]] = {}
    outcomes: Counter[str] = Counter()
    policy_ids: list[str] = []
    adapter_reasons: Counter[str] = Counter()
    engine_uncertainty_reasons: Counter[str] = Counter()
    for record in records:
        if record.get("split") != split:
            raise ValueError(f"expected only {split} rows, found {record.get('split')}")
        projection = project_record(record)
        result = _run_engine(projection)
        outcomes["all_cases"] += 1
        adapter_reasons.update(projection.review_reasons)
        expected = expected_types(record, Tolerances())
        predicted = {finding.type for finding in result.findings}
        if expected is not None and not projection.review_reasons and not result.review:
            outcomes["exactly_mappable_cases"] += 1
            for kind in expected | predicted:
                counts = typed.setdefault(kind, Counter())
                counts["tp"] += int(kind in expected and kind in predicted)
                counts["fp"] += int(kind in predicted and kind not in expected)
                counts["fn"] += int(kind in expected and kind not in predicted)
        freight_policy_diff = any(
            POLICY_DIFFERENCE_REASON in reason for reason in projection.review_reasons
        )
        if freight_policy_diff:
            outcomes["freight_policy_difference_cases"] += 1
            policy_ids.append(str(record.get("case_id")))
        blocked = bool(projection.review_reasons or result.review or result.findings)
        if blocked:
            outcomes["review_cases"] += 1
        else:
            outcomes["auto_approved_cases"] += 1
            if str(record.get("tolerance_verdict", "")).startswith("REJECT"):
                if freight_policy_diff:
                    outcomes["policy_difference_not_engine_error"] += 1
                else:
                    outcomes["wrong_auto_approvals"] += 1
        outcomes["adapter_gated_cases"] += int(bool(projection.review_reasons))
        outcomes["engine_finding_cases"] += int(bool(result.findings))
        outcomes["engine_uncertain_cases"] += int(bool(result.review))
        for message in result.review:
            reason = re.sub(r"^[^:]+:[^:]+:[^:]+:", "", message)
            engine_uncertainty_reasons[reason] += 1
    total = outcomes["all_cases"]
    typed_metrics = {}
    for kind, counts in sorted(typed.items()):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        typed_metrics[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    for kind in get_args(DiscrepancyType):
        typed_metrics.setdefault(
            kind, {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None}
        )
    return {
        "dataset": f"DevLCodes/three-way-matching-dataset {split}",
        "crosswalk_version": CROSSWALK_VERSION,
        "tuning_status": (
            "train-only development measurement"
            if split == "train"
            else "one-shot held-out source evaluation; no tuning permitted"
        ),
        "total_cases": total,
        "typed_metrics": {
            "denominator_cases": outcomes["exactly_mappable_cases"],
            "by_discrepancy_type": typed_metrics,
            "interpretation": (
                "No per-type estimates when the denominator is zero; missing source fields "
                "and engine uncertainty prevent an exact case-level crosswalk."
            ),
        },
        "all_case_outcomes": {
            **{
                key: outcomes[key]
                for key in (
                    "all_cases",
                    "review_cases",
                    "auto_approved_cases",
                    "wrong_auto_approvals",
                    "adapter_gated_cases",
                    "engine_finding_cases",
                    "engine_uncertain_cases",
                    "freight_policy_difference_cases",
                    "exactly_mappable_cases",
                    "policy_difference_not_engine_error",
                )
            },
            "review_rate": outcomes["review_cases"] / total if total else None,
            "freight_policy_difference_case_count": len(policy_ids),
            "freight_policy_difference_case_id_examples": policy_ids[:12],
            "adapter_review_reason_counts": dict(adapter_reasons),
            "engine_uncertainty_reason_counts": dict(engine_uncertainty_reasons),
        },
        "notes": [
            "Every source case remains in all-case counts, including unmappable cases.",
            "Engine findings and adapter gates both prevent auto-approval and count as review.",
            "Nonzero freight is an unsupported-rule policy difference, not an engine result.",
            "Typed precision/recall are per-case type presence on exactly mappable cases.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    baseline = subparsers.add_parser("baseline")
    baseline.add_argument("train_jsonl", type=Path)
    baseline.add_argument("--out", type=Path, required=True)
    evaluate = subparsers.add_parser("evaluate-train")
    evaluate.add_argument("train_jsonl", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("train_jsonl", type=Path)
    freeze.add_argument("--train-report", type=Path, required=True)
    freeze.add_argument("--baseline", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    test_once = subparsers.add_parser("test-once")
    test_once.add_argument("test_jsonl", type=Path)
    test_once.add_argument("--freeze", type=Path, required=True)
    test_once.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "baseline":
        report = save_engine_baseline(args.train_jsonl, args.out)
    elif args.command == "evaluate-train":
        report = evaluate_train(args.train_jsonl)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif args.command == "freeze":
        report = freeze_candidate(args.train_jsonl, args.train_report, args.baseline, args.out)
    else:
        report = evaluate_test_once(args.test_jsonl, args.freeze, args.out)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()

"""Development-only error inventory. Labels are read here, never by the engine."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from auditmate.annotation import Annotation
from auditmate.reconciliation import observed_document, reconcile
from auditmate.reconciliation_eval import triples
from auditmate.transaction import Transaction


def classify(direction: str, kind: str, row, po_rows, reasons: list[str]) -> tuple[str, str]:
    """Triage from observed evidence; adjudication remains separate from scoring.

    Review is an independent disposition, not a replacement for root cause.
    """
    missing = []
    if row:
        if kind == "sku_conflict" and (
            not row.cells.get("sku")
            or not any(
                p.cells.get("sku")
                and p.cells["description"].value == row.cells["description"].value
                for p in po_rows
                if p.cells.get("description") and row.cells.get("description")
            )
        ):
            missing.append("SKU on comparable PO row")
        if kind in {
            "qty_invoiced_exceeds_delivered",
            "qty_delivered_exceeds_ordered",
            "price_differs_from_po",
        }:
            if "unit" not in row.cells or any("unit" not in p.cells for p in po_rows):
                missing.append("unit on one or more comparable rows")
    if kind == "tax_error" and reasons and any("missing tax rate" in r for r in reasons):
        missing.append("line tax rate")
    if missing:
        return "missing_data", "; ".join(missing)
    if kind == "item_not_on_po" and reasons and any("unresolved line match" in r for r in reasons):
        return "missing_data", "No unique observable link or evidence of item origin"
    if kind == "item_not_on_po":
        return (
            "spec_or_label_problem",
            "G7 extra row may repeat an ordered SKU/description; origin is not observable",
        )
    if direction == "false_positive" and kind in {
        "line_total_error",
        "qty_invoiced_exceeds_delivered",
        "qty_delivered_exceeds_ordered",
    }:
        return (
            "spec_or_label_problem",
            "check independent arithmetic/aggregate violation against single-injection label",
        )
    if reasons:
        return "missing_data", "; ".join(reasons)
    return "engine_bug", "unresolved discrepancy with no local review; inspect evidence"


def audit(root: Path, splits: Path, split: str) -> dict:
    if split not in {"train", "validation"}:
        raise ValueError("development splits only")
    manifest = json.loads(splits.read_text(encoding="utf-8"))["documents"]
    groups = defaultdict(list)
    for doc, entry in manifest.items():
        if entry["split"] == split:
            groups[entry["transaction_id"]].append(doc)
    cases = []
    for tid, ids in sorted(groups.items()):
        txn = Transaction.model_validate_json((root / "transactions" / f"{tid}.json").read_bytes())
        if {d.doc_id for d in txn.documents} != set(ids):
            raise ValueError("split mismatch")
        anns = {
            i: Annotation.model_validate_json((root / "annotations" / f"{i}.json").read_bytes())
            for i in ids
        }
        result = reconcile(
            tuple(observed_document(a) for a in anns.values()),
            txn.tolerances,
            (txn.vendor.name, *txn.vendor.aliases),
        )
        predicted = triples(result.findings)
        truth = {(d.type, d.document, d.location) for d in txn.discrepancies}
        for direction, errors in (
            ("false_positive", predicted - truth),
            ("miss", truth - predicted),
        ):
            for kind, doc, loc in sorted(errors):
                reasons = [r for r in result.review if r.startswith(f"{doc}:{loc}:")]
                # This is a triage signal, not a replacement for adjudication.
                row_match = re.match(r"line_items\[(\d+)\]", loc)
                row_id = int(row_match[1]) if row_match else None
                row = next((r for r in anns[doc].line_items if r.row == row_id), None)
                related = (
                    [r for r in result.review if r.startswith(f"{doc}:line_items[{row_id}].")]
                    if row_id is not None
                    else reasons
                )
                finding = next(
                    (
                        f
                        for f in result.findings
                        if (f.type, f.document, f.location) == (kind, doc, loc)
                    ),
                    None,
                )
                po = next(a for a in anns.values() if a.doc_type == "purchase_order")
                category, rationale = classify(
                    direction, kind, row, po.line_items, related or reasons
                )
                cases.append(
                    {
                        "transaction": tid,
                        "type": kind,
                        "document": doc,
                        "location": loc,
                        "direction": direction,
                        "category": category,
                        "rationale": rationale,
                        "disposition": "review"
                        if (kind, doc, loc) in result.review_rules
                        else "silent",
                        "review_reasons": related or reasons,
                        "observed_columns": {k: v.value for k, v in row.cells.items()}
                        if row
                        else None,
                        "finding_values": [finding.expected, finding.actual] if finding else None,
                        "po_columns": [
                            {k: v.value for k, v in r.cells.items()} for r in po.line_items
                        ]
                        if row
                        else None,
                    }
                )
    counts = Counter((c["direction"], c["type"], c["category"], c["disposition"]) for c in cases)
    return {
        "split": split,
        "transactions": len(groups),
        "cases": cases,
        "counts": [
            {"direction": d, "type": t, "category": c, "disposition": r, "count": n}
            for (d, t, c, r), n in sorted(counts.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.splits, args.split)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()

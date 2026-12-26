"""Benchmark adapter and scorer. This is the only reconciliation module reading labels.

The engine receives projected observations, never Transaction or item truth.
Only explicitly selected train/validation transactions may be evaluated here.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import get_args

from auditmate.annotation import Annotation
from auditmate.reconciliation import observed_document, reconcile
from auditmate.transaction import DiscrepancyType, Transaction

TYPES = get_args(DiscrepancyType)


def triples(findings) -> set[tuple[str, str, str]]:
    return {(f.type, f.document, f.location) for f in findings}


def score(predicted: set, truth: set) -> dict:
    tp, fp, fn = len(predicted & truth), len(predicted - truth), len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def evaluate(root: Path, splits: Path, split: str, aliases: tuple[str, ...] = ()) -> dict:
    if split not in {"train", "validation"}:
        raise ValueError("only train and validation are permitted during development")
    return _evaluate(root, splits, split, aliases)


def _evaluate(root: Path, splits: Path, split: str, aliases: tuple[str, ...] = ()) -> dict:
    """Shared scoring implementation; held-out use requires the frozen runner."""
    manifest = json.loads(splits.read_text(encoding="utf-8"))["documents"]
    groups = defaultdict(list)
    for doc_id, entry in manifest.items():
        if entry["split"] == split:
            groups[entry["transaction_id"]].append(doc_id)
    by_type = {kind: Counter() for kind in TYPES}
    samples, links, classes = [], Counter(), Counter()
    dispositions = Counter()
    for tid, doc_ids in sorted(groups.items()):
        txn = Transaction.model_validate_json((root / "transactions" / f"{tid}.json").read_bytes())
        if {d.doc_id for d in txn.documents} != set(doc_ids):
            raise ValueError(f"split/document mismatch for {tid}")
        annotations = [
            Annotation.model_validate_json((root / "annotations" / f"{i}.json").read_bytes())
            for i in sorted(doc_ids)
        ]
        result = reconcile(
            tuple(observed_document(a) for a in annotations),
            txn.tolerances,
            (txn.vendor.name, *txn.vendor.aliases, *aliases),
        )
        pred = triples(result.findings)
        truth = {(d.type, d.document, d.location) for d in txn.discrepancies}
        for triple in truth - pred:
            dispositions["reviewed_miss" if triple in result.review_rules else "silent_miss"] += 1
        dispositions["reviewed_transactions"] += bool(result.review)
        transaction_counts = {}
        for kind in TYPES:
            metrics = score({p for p in pred if p[0] == kind}, {t for t in truth if t[0] == kind})
            transaction_counts[kind] = Counter({k: metrics[k] for k in ("tp", "fp", "fn")})
            by_type[kind].update(transaction_counts[kind])
        samples.append(transaction_counts)
        cls = (
            "discrepancy" if truth else "legitimate_only" if txn.legitimate_differences else "clean"
        )
        classes[cls + "_transactions"] += 1
        if not truth:
            classes[cls + "_findings"] += len(pred)
        classes["needs_review"] += bool(result.review)
        po = next(a for a in annotations if a.doc_type == "purchase_order")
        expected = {
            (a.doc_id, r.row, p.row)
            for a in annotations
            if a.doc_type != "purchase_order"
            for r in a.line_items
            for p in po.line_items
            if set(r.line_keys) & set(p.line_keys)
        }
        actual = {(link.document, link.row, link.po_row) for link in result.links}
        links.update(
            {
                "tp": len(actual & expected),
                "fp": len(actual - expected),
                "fn": len(expected - actual),
            }
        )
        for basis in ("sku", "fallback"):
            selected = {
                (link.document, link.row, link.po_row)
                for link in result.links
                if link.basis == basis
            }
            links[basis + "_correct"] += len(selected & expected)
            links[basis + "_total"] += len(selected)

    def ratios(c):
        tp, fp, fn = (c[k] for k in ("tp", "fp", "fn"))
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        }

    total = sum(by_type.values(), Counter())
    rng = random.Random(2026)
    boot = []
    type_boot = {kind: [] for kind in TYPES}
    for _ in range(1000 if samples else 0):
        per_type = {kind: Counter() for kind in TYPES}
        for sample in (rng.choice(samples) for _ in samples):
            for kind in TYPES:
                per_type[kind].update(sample[kind])
        boot.append(ratios(sum(per_type.values(), Counter())))
        for kind in TYPES:
            type_boot[kind].append(ratios(per_type[kind]))

    def interval(metric, draws):
        values = sorted(b[metric] for b in draws if b[metric] is not None)
        return (
            [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]
            if values
            else None
        )

    return {
        "split": split,
        "transactions": len(groups),
        "overall": ratios(total),
        "by_type": {k: ratios(v) for k, v in by_type.items()},
        "classes": dict(classes),
        "miss_dispositions": dict(dispositions),
        "scoring_note": "Reviewed misses remain false negatives in strict recall.",
        "false_alarms_per_transaction": {
            cls: classes[cls + "_findings"] / classes[cls + "_transactions"]
            if classes[cls + "_transactions"]
            else None
            for cls in ("clean", "legitimate_only")
        },
        "matching": ratios(links),
        "basis_correct_and_total": {k: v for k, v in links.items() if "_" in k},
        "transaction_bootstrap_95": {m: interval(m, boot) for m in ("precision", "recall", "f1")},
        "by_type_bootstrap_95": {
            kind: {m: interval(m, draws) for m in ("precision", "recall", "f1")}
            for kind, draws in type_boot.items()
        },
        "mode": "canonical annotation values; no extraction-model run",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.splits, args.split), indent=2))


if __name__ == "__main__":
    main()

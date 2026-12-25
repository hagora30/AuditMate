"""Compare fixed reference checks on saved train/dev predictions; no OCR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from auditmate.entity_reference import LinkManifest, load_registry
from auditmate.gate_b_business_review import business_equal
from auditmate.gate_b_hybrid_review import evidence_for, load
from auditmate.gate_b_multiocr_compare import read_rows, review_stats
from auditmate.gate_b_reference_policy import TrustedContext, decide
from auditmate.gate_b_signals import date_value
from auditmate.text_norm import date_candidates


def run(
    root: Path,
    names: Path,
    candidate: Path,
    review: Path,
    previous: Path,
    out: Path,
    registry_path: Path | None = None,
    links_path: Path | None = None,
) -> dict:
    if out.exists():
        raise FileExistsError(out)
    registry, digest = load_registry(registry_path) if registry_path else (None, None)
    links = LinkManifest.model_validate_json(links_path.read_bytes()) if links_path else None
    if links and (not registry or links.registry_sha256 != digest):
        raise ValueError("verified links require the matching registry hash")
    # No source of independently verified document-to-entity links exists in
    # the synthetic manifests. Never infer those links from truth or IDs.
    rows = load(root, names, candidate, review)
    prior = {r["key"]: r for r in read_rows(previous)}
    if prior.keys() != {r["key"] for r in rows}:
        raise ValueError("previous decisions differ")
    evidence = evidence_for(rows)
    for r in rows:
        r["wrong"] = int(not business_equal(r))
    baseline, proposed = {}, {}
    linked = recovered = 0
    candidate_wrong = {}
    for r in rows:
        k = r["key"]
        baseline[k] = prior[k]["candidate_review"] == "True"
        if r["kind"] == "name":
            baseline[k] = bool(
                [f for f in r["flags"].split("|") if f and f != "low_or_invalid_confidence"]
                or not r["prediction"].strip()
                or not evidence[k]["name_support"]
            )
        link = links.documents.get(k.rsplit("#", 1)[0]) if links else None
        ctx = (
            TrustedContext(link.supplier_id, link.customer_id, link.transaction_reference)
            if link
            else None
        )
        linked += bool(link)
        proposed[k] = bool(decide(r, evidence[k], registry, ctx))
        candidate_wrong[k] = r["wrong"]
        if link and registry and r["kind"] == "date" and not proposed[k]:
            if len(date_candidates(r["prediction"])) > 1:
                ref = (
                    registry.transaction(link.transaction_reference)
                    if link.transaction_reference
                    else None
                )
                supplier = link.supplier_id or (ref.supplier_id if ref else None)
                resolved = registry.resolve_date(r["prediction"], supplier)
                if resolved:
                    recovered += 1
                    candidate_wrong[k] = int(resolved.isoformat() != date_value(r["label"]))
    result = {
        "status": "development diagnostic only; links require independent upstream attestation",
        "registry_sha256": digest,
        "linked_fields": linked,
        "total_fields": len(rows),
        "reference_backed_date_recoveries": recovered,
        "partitions": {},
    }
    for part in ("calibration", "check"):
        group = [r for r in rows if r["partition"] == part]
        scored = [{**r, "wrong": candidate_wrong[r["key"]]} for r in group]
        result["partitions"][part] = {
            name: {
                "overall": review_stats(selected, flags),
                "by_kind": {
                    kind: review_stats([r for r in selected if r["kind"] == kind], flags)
                    for kind in sorted({r["kind"] for r in group})
                },
            }
            for name, flags, selected in (
                ("strict_baseline", baseline, group),
                ("reference_checks", proposed, scored),
            )
        }
    out.mkdir()
    (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for arg in ("names", "candidate", "review", "previous", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--links", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.root,
                args.names,
                args.candidate,
                args.review,
                args.previous,
                args.out,
                args.registry,
                args.links,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

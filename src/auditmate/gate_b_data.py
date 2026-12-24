"""Export recognition crops from train transactions for fitting and development.

The development subset is derived from train, never from validation or test_seen.
Labels are the printed surface strings, preserving Arabic digits and script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from auditmate.synth_field_eval import iter_field_crops
from auditmate.synth_ocr_eval import load_splits


def training_subset(transaction_id: str, seed: int, dev_percent: int = 10) -> str:
    """Assign an entire transaction to one subset using a stable hash."""
    if not transaction_id or not 0 < dev_percent < 100:
        raise ValueError("transaction_id and a dev_percent between 1 and 99 are required")
    digest = hashlib.sha256(f"{seed}:gate-b:{transaction_id}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") % 100 < dev_percent else "fit"


def export_training_crops(root: Path, out: Path, *, seed: int = 0, dev_percent: int = 10) -> dict:
    """Write PNG crops, Paddle-style path/tab/text lists and a split manifest.

    Refuse an existing destination to avoid mixing exports. Only single-line
    critical fields are exported; skips are counted by the crop iterator.
    """
    training_subset("check", seed, dev_percent)
    splits = load_splits(root)
    doc_ids = sorted(doc for doc, meta in splits.items() if meta["split"] == "train")
    if not doc_ids:
        raise ValueError("no train documents")
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    # Validate grouping before creating output; missing IDs would risk leakage.
    subsets = {
        doc: training_subset(splits[doc]["transaction_id"], seed, dev_percent) for doc in doc_ids
    }
    out.mkdir(parents=True)
    for subset in ("fit", "dev"):
        (out / subset).mkdir()
    counts: Counter = Counter()
    skipped: Counter = Counter()
    entries = []
    with (
        (out / "fit.txt").open("w", encoding="utf-8", newline="\n") as fit,
        (out / "dev.txt").open("w", encoding="utf-8", newline="\n") as dev,
    ):
        lists = {"fit": fit, "dev": dev}
        for crop in iter_field_crops(root, doc_ids, splits, skipped=skipped):
            subset = subsets[crop.doc_id]
            if any(c in crop.surface for c in "\t\r\n"):
                raise ValueError(f"label contains a list delimiter: {crop.key}")
            filename = hashlib.sha256(crop.key.encode()).hexdigest() + ".png"
            rel = f"{subset}/{filename}"
            crop.image.save(out / rel, format="PNG")
            lists[subset].write(f"{rel}\t{crop.surface}\n")
            counts[subset] += 1
            entries.append(
                {
                    "key": crop.key,
                    "transaction_id": splits[crop.doc_id]["transaction_id"],
                    "subset": subset,
                    "path": rel,
                    "field": crop.field,
                    "kind": crop.kind,
                    "label": crop.surface,
                }
            )
    manifest = {
        "format_version": "1",
        "source_split": "train",
        "seed": seed,
        "dev_percent": dev_percent,
        "fields": "critical",
        "documents": len(doc_ids),
        "transactions_by_subset": {
            subset: len({splits[d]["transaction_id"] for d in doc_ids if subsets[d] == subset})
            for subset in ("fit", "dev")
        },
        "crops_by_subset": dict(counts),
        "skipped": dict(skipped),
        "entries": entries,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export train-only Gate B recognition crops.")
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dev-percent", type=int, default=10)
    args = parser.parse_args(argv)
    manifest = export_training_crops(
        args.root, args.out, seed=args.seed, dev_percent=args.dev_percent
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "entries"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

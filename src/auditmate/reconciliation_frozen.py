"""One-shot held-out scoring using a precomputed code and input manifest hash.

The consumed marker is created before reading held-out transaction contents.
An interrupted run consumes the set too. Output belongs outside the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from auditmate.reconciliation_eval import _evaluate

FROZEN_FILES = (
    "src/auditmate/reconciliation.py",
    "src/auditmate/reconciliation_eval.py",
    "src/auditmate/reconciliation_frozen.py",
    "src/auditmate/annotation.py",
    "src/auditmate/transaction.py",
    "src/auditmate/text_norm.py",
    "docs/reconciliation-benchmark-spec.md",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(repo: Path, splits: Path) -> dict:
    return {
        "version": 1,
        "files": {f: digest(repo / f) for f in FROZEN_FILES},
        "splits_sha256": digest(splits),
    }


def run(root: Path, splits: Path, freeze: Path, out: Path, repo: Path) -> dict:
    expected = json.loads(freeze.read_text(encoding="utf-8"))
    if expected != fingerprint(repo, splits):
        raise ValueError("frozen code or split manifest changed")
    if out.exists():
        raise FileExistsError(out)
    marker = freeze.with_suffix(".consumed")
    with marker.open("x", encoding="utf-8") as f:
        f.write(f"held-out evaluation started; split manifest {expected['splits_sha256']}\n")
    report = _evaluate(root, splits, "test_seen")
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.splits, args.freeze, args.out, Path.cwd())


if __name__ == "__main__":
    main()

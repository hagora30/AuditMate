from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import PIL

from auditmate.generator.annotation_builder import AnnotationBuildError, build_annotation
from auditmate.generator.content_checks import check_sampled
from auditmate.generator.degradation import (
    DEGRADATION_FORMAT_VERSION,
    choose_document_level,
    process_document_pages,
)
from auditmate.generator.degrade_spec import (
    DegradationConfig,
    config_digest,
)
from auditmate.generator.discrepancy_injection import (
    DISCREPANCY_TYPES,
    inject_discrepancy,
)
from auditmate.generator.geometry import check_geometry
from auditmate.generator.html_render import RenderPlan, build_document_html
from auditmate.generator.pools import Pools, pools_digest
from auditmate.generator.render import RenderError, RenderResult
from auditmate.generator.sampler import SampledTransaction, SamplerConfig, sample_transaction
from auditmate.generator.templates import (
    HELD_OUT_FONTS,
    REGISTRY,
    TemplateSpec,
    assign_templates,
    get_template,
    templates_for,
)
from auditmate.transaction_validator import validate_transaction
from auditmate.validator import Issue, validate_annotation

FORMAT_VERSION = "0.2"
SUBSETS = ("train", "validation", "test_seen", "test_unseen")
SUBSETS_OF_SPLIT: dict[str, tuple[str, ...]] = {
    "dev": ("train", "validation", "test_seen"),
    "heldout": ("test_unseen",),
}
_DEV_BOUNDS = (("train", 80), ("validation", 90), ("test_seen", 100))  # cumulative percent
_MAX_REASONS = 10

Gate = Literal["render", "geometry", "degradation", "annotation", "transaction"]


class Renderer(Protocol):
    def render(self, plan: RenderPlan, out_dir: Path) -> RenderResult: ...


@dataclass(frozen=True)
class SplitEntry:
    doc_id: str
    transaction_id: str
    subset: str
    template_id: str
    font_id: str
    name_pool_id: str
    degradation_level: str

    def as_json(self) -> dict[str, str]:
        return {
            "split": self.subset,
            "transaction_id": self.transaction_id,
            "template_id": self.template_id,
            "font_id": self.font_id,
            "name_pool_id": self.name_pool_id,
            "degradation_level": self.degradation_level,
        }


@dataclass(frozen=True)
class Rejection:
    transaction_id: str
    gate: Gate
    reasons: tuple[str, ...]
    page_counts: dict[str, int] | None = None


@dataclass(frozen=True)
class AcceptedTransaction:
    transaction_id: str
    subset: str
    entries: tuple[SplitEntry, ...]
    page_counts: dict[str, int] | None = None


@dataclass(frozen=True)
class BuildReport:
    split: str
    accepted: tuple[AcceptedTransaction, ...]
    rejected: tuple[Rejection, ...]
    separation_issues: tuple[Issue, ...]
    degradation_summary: dict[str, Any] | None = None
    discrepancy_summary: dict[str, Any] | None = None


# ----------------------------------------------------------------- deterministic choices


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


def subset_for(transaction_id: str, split: str, master_seed: int) -> str:
    """Subset of a transaction: by hash for the dev split, test_unseen for held-out."""
    if split == "heldout":
        return "test_unseen"
    if split != "dev":
        raise ValueError(f"unknown split {split!r}")
    bucket = int.from_bytes(_digest(f"{master_seed}:subset:{transaction_id}")[:8], "big") % 100
    return next(name for name, bound in _DEV_BOUNDS if bucket < bound)


def template_rng(master_seed: int, split: str, index: int) -> random.Random:
    return random.Random(
        int.from_bytes(_digest(f"{master_seed}:templates:{split}:{index}")[:8], "big")
    )


def assign_document_templates(
    sampled: SampledTransaction, master_seed: int
) -> dict[str, TemplateSpec]:
    """The purchase order uses the buyer's template; delivery records and invoice the vendor's."""
    buyer, vendor = assign_templates(
        template_rng(master_seed, sampled.split, sampled.index), sampled.split
    )
    if any(d.type == "sku_conflict" for d in sampled.transaction.discrepancies):
        # SKU conflicts need a visible SKU cell. Compact templates omit that column,
        # so use a compatible vendor template for the invoice and its delivery records.
        compatible = tuple(
            template for template in templates_for(sampled.split) if template.columns != "compact"
        )
        vendor = compatible[
            template_rng(master_seed, sampled.split, sampled.index + 1_000_000).randrange(
                len(compatible)
            )
        ]
    return {
        ref.doc_id: buyer if ref.doc_type == "purchase_order" else vendor
        for ref in sampled.transaction.documents
    }


def name_pool_id(split: str) -> str:
    return f"pool_{split}"


# ------------------------------------------------------------------------- one transaction


def remove_transaction_files(out_dir: Path, transaction_id: str, doc_ids: Sequence[str]) -> None:
    root = Path(out_dir)
    for doc_id in doc_ids:
        for pattern in (
            f"html/{doc_id}.html",
            f"pdf/{doc_id}.pdf",
            f"annotations/{doc_id}.json",
            f"degradation/{doc_id}.json",
            f"images/{doc_id}_p*.png",
        ):
            for path in root.glob(pattern):
                path.unlink()
    (root / "transactions" / f"{transaction_id}.json").unlink(missing_ok=True)


def _reasons(doc_id: str | None, issues: Sequence[Any]) -> tuple[str, ...]:
    prefix = f"{doc_id}: " if doc_id else ""
    lines = [f"{prefix}{i.code} {i.path} {i.message}" for i in issues[:_MAX_REASONS]]
    if len(issues) > _MAX_REASONS:
        lines.append(f"... and {len(issues) - _MAX_REASONS} more")
    return tuple(lines)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build_transaction(
    sampled: SampledTransaction,
    *,
    renderer: Renderer,
    out_dir: Path,
    fonts_uri: str,
    master_seed: int,
    degradation_config: DegradationConfig,
    degradation_levels: Mapping[str, str],
) -> AcceptedTransaction | Rejection:
    """Render, gate and write one transaction; return it accepted, or rejected with no files."""
    out = Path(out_dir)
    txn = sampled.transaction
    doc_ids = [ref.doc_id for ref in txn.documents]
    templates = assign_document_templates(sampled, master_seed)
    subset = subset_for(txn.transaction_id, sampled.split, master_seed)
    page_counts: dict[str, int] = {}

    def reject(gate: Gate, reasons: tuple[str, ...]) -> Rejection:
        remove_transaction_files(out, txn.transaction_id, doc_ids)
        return Rejection(txn.transaction_id, gate, reasons, dict(page_counts))

    annotations = {}
    sidecars: dict[str, dict[str, Any]] = {}
    gate: Gate = "render"
    try:
        for ref in txn.documents:
            content, template = sampled.documents[ref.doc_id], templates[ref.doc_id]
            gate = "render"
            plan = build_document_html(content, template, fonts_uri, master_seed)
            page_counts[ref.doc_id] = plan.pages
            result = renderer.render(plan, out)

            gate = "geometry"
            issues = check_geometry(plan.words, result.geometry, expected_pages=plan.pages)
            if issues:
                return reject(gate, _reasons(ref.doc_id, issues))

            gate = "degradation"
            degraded = process_document_pages(
                result.image_paths,
                result.geometry,
                plan.words,
                doc_id=ref.doc_id,
                master_seed=master_seed,
                level=degradation_levels[ref.doc_id],
                config=degradation_config,
            )
            sidecars[ref.doc_id] = degraded.sidecar

            gate = "annotation"
            images = [path.relative_to(out).as_posix() for path in result.image_paths]
            annotation = build_annotation(
                plan,
                degraded.geometry,
                content,
                images=images,
                seed=master_seed,
                degradation_level=degradation_levels[ref.doc_id],
            )
            issues = validate_annotation(annotation)
            if issues:
                return reject(gate, _reasons(ref.doc_id, issues))
            annotations[ref.doc_id] = annotation

        gate = "transaction"
        issues = validate_transaction(txn, annotations)
        if issues:
            return reject(gate, _reasons(None, issues))
    except (RenderError, AnnotationBuildError, ValueError) as error:
        return reject(gate, (f"{type(error).__name__}: {error}",))

    for doc_id, annotation in annotations.items():
        (out / "annotations").mkdir(parents=True, exist_ok=True)
        (out / "annotations" / f"{doc_id}.json").write_text(
            annotation.model_dump_json(indent=1) + "\n", encoding="utf-8"
        )
        _write_json(out / "degradation" / f"{doc_id}.json", sidecars[doc_id])
    (out / "transactions").mkdir(parents=True, exist_ok=True)
    (out / "transactions" / f"{txn.transaction_id}.json").write_text(
        txn.model_dump_json(indent=1) + "\n", encoding="utf-8"
    )
    entries = tuple(
        SplitEntry(
            doc_id=doc_id,
            transaction_id=txn.transaction_id,
            subset=subset,
            template_id=templates[doc_id].template_id,
            font_id=templates[doc_id].font,
            name_pool_id=name_pool_id(sampled.split),
            degradation_level=annotations[doc_id].meta.degradation_level or "clean",
        )
        for doc_id in doc_ids
    )
    return AcceptedTransaction(txn.transaction_id, subset, entries, dict(page_counts))


# ------------------------------------------------------------------- separation and records


def check_separation(documents: Mapping[str, Mapping[str, str]]) -> list[Issue]:
    """Held-out templates, fonts and name pools appear only in test_unseen, and all
    documents of one transaction share a subset. ``documents`` is the ``splits.json`` map."""
    issues: list[Issue] = []
    subset_of: dict[str, set[str]] = {}
    for doc_id, entry in documents.items():
        subset = entry["split"]
        if subset not in SUBSETS:
            issues.append(Issue("UNKNOWN_SUBSET", doc_id, f"{subset!r}"))
            continue
        subset_of.setdefault(entry["transaction_id"], set()).add(subset)
        try:
            template_held_out = get_template(entry["template_id"]).split == "heldout"
        except StopIteration:
            issues.append(Issue("UNKNOWN_TEMPLATE", doc_id, f"{entry['template_id']!r}"))
            continue
        font_held_out = entry["font_id"] in HELD_OUT_FONTS
        pool_held_out = entry["name_pool_id"] == name_pool_id("heldout")
        unseen = subset == "test_unseen"
        if not unseen:
            if template_held_out:
                issues.append(Issue("HELD_OUT_TEMPLATE", doc_id, f"in {subset}"))
            if font_held_out:
                issues.append(Issue("HELD_OUT_FONT", doc_id, f"in {subset}"))
            if pool_held_out:
                issues.append(Issue("HELD_OUT_POOL", doc_id, f"in {subset}"))
        else:
            if not template_held_out:
                issues.append(Issue("UNSEEN_USES_DEV_TEMPLATE", doc_id, entry["template_id"]))
            if not pool_held_out:
                issues.append(Issue("UNSEEN_USES_DEV_POOL", doc_id, entry["name_pool_id"]))
    for transaction_id, subsets in sorted(subset_of.items()):
        if len(subsets) > 1:
            issues.append(Issue("TRANSACTION_SPLIT", transaction_id, f"in {sorted(subsets)}"))
    return issues


def templates_digest() -> str:
    payload = json.dumps([asdict(t) for t in REGISTRY], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def font_hashes(fonts_dir: Path) -> dict[str, str]:
    root = Path(fonts_dir)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".ttf", ".otf"}
    }


def _read_json(path: Path, default: dict) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


# ---------------------------------------------------------------------------- the dataset


def build_dataset(
    config: SamplerConfig,
    pools: Pools,
    *,
    renderer: Renderer,
    out_dir: Path,
    fonts_dir: Path,
    browser_version: str,
    count: int,
    start_index: int = 0,
    degradation_config: DegradationConfig | None = None,
    discrepancy_share: float = 0.4,
) -> BuildReport:
    """Build ``count`` transactions of ``pools.split`` and update ``splits.json`` and
    ``manifest.json``. Entries of the other split are kept; entries of this split are
    replaced, so a re-run replaces its own records (stale files are not deleted)."""
    out = Path(out_dir)
    if not 0.0 <= discrepancy_share <= 1.0:
        raise ValueError("discrepancy_share must be between 0 and 1")
    out.mkdir(parents=True, exist_ok=True)
    degradation_config = degradation_config or DegradationConfig()
    fonts_uri = Path(fonts_dir).resolve().as_uri()
    accepted: list[AcceptedTransaction] = []
    rejected: list[Rejection] = []
    assignments: list[tuple[str, dict[str, str], bool, dict[str, int]]] = []
    discrepancy_counts = {kind: 0 for kind in DISCREPANCY_TYPES}
    injected_by_subset: Counter[str] = Counter()
    # Recompute the per-subset injection ordinal for earlier indices so segmented
    # rebuilds choose the same discrepancy type as a single uninterrupted build.
    for previous_index in range(start_index):
        previous_id = f"txn_{pools.split[0]}{previous_index:06d}"
        key = _digest(f"{config.master_seed}:discrepancy-assignment:{previous_id}")
        bucket = int.from_bytes(key[:8], "big") / 2**64
        if bucket < discrepancy_share:
            previous_subset = subset_for(previous_id, pools.split, config.master_seed)
            injected_by_subset[previous_subset] += 1
    for index in range(start_index, start_index + count):
        sampled = sample_transaction(index, config, pools)
        # Injection is a separate deterministic stage: the sampler and its content
        # checks always produce clean or legitimate-only transaction contents.
        sampling_issues = check_sampled(sampled)
        if sampling_issues:
            details = "; ".join(
                f"{issue.code} {issue.path} {issue.message}" for issue in sampling_issues
            )
            raise ValueError(f"sampler output failed content checks: {details}")
        injection_key = _digest(
            f"{config.master_seed}:discrepancy-assignment:{sampled.transaction.transaction_id}"
        )
        injection_bucket = int.from_bytes(injection_key[:8], "big") / 2**64
        if injection_bucket < discrepancy_share:
            subset_for_types = subset_for(
                sampled.transaction.transaction_id, pools.split, config.master_seed
            )
            type_index = injected_by_subset[subset_for_types] % len(DISCREPANCY_TYPES)
            discrepancy_type = DISCREPANCY_TYPES[type_index]
            sampled = inject_discrepancy(sampled, discrepancy_type)
            discrepancy_counts[discrepancy_type] += 1
            injected_by_subset[subset_for_types] += 1
        levels = {
            ref.doc_id: choose_document_level(degradation_config, config.master_seed, ref.doc_id)
            for ref in sampled.transaction.documents
        }
        result = build_transaction(
            sampled,
            renderer=renderer,
            out_dir=out,
            fonts_uri=fonts_uri,
            master_seed=config.master_seed,
            degradation_config=degradation_config,
            degradation_levels=levels,
        )
        is_rejected = isinstance(result, Rejection)
        (rejected if is_rejected else accepted).append(result)
        assignments.append(
            (
                sampled.transaction.transaction_id,
                levels,
                is_rejected,
                result.page_counts or {},
            )
        )

    owned = SUBSETS_OF_SPLIT[pools.split]
    splits_path = out / "splits.json"
    documents = {
        doc_id: entry
        for doc_id, entry in _read_json(splits_path, {"documents": {}})["documents"].items()
        if entry["split"] not in owned
    }
    for transaction in accepted:
        for entry in transaction.entries:
            documents[entry.doc_id] = entry.as_json()
    _write_json(splits_path, {"format_version": FORMAT_VERSION, "documents": documents})

    manifest_path = out / "manifest.json"
    runs = _read_json(manifest_path, {"runs": {}})["runs"]
    level_stats: dict[str, dict[str, Any]] = {}
    for level in degradation_config.levels:
        selected = [
            (transaction_id, levels, was_rejected, page_counts)
            for transaction_id, levels, was_rejected, page_counts in assignments
            if level in levels.values()
        ]
        assigned_doc_ids = [
            doc_id
            for _, levels, _, _ in selected
            for doc_id, value in levels.items()
            if value == level
        ]
        accepted_doc_ids = [
            doc_id
            for transaction_id, levels, was_rejected, _ in selected
            if not was_rejected
            for doc_id, value in levels.items()
            if value == level
        ]
        accepted_pages = sum(
            len(_read_json(out / "degradation" / f"{doc_id}.json", {}).get("pages_detail", []))
            for doc_id in accepted_doc_ids
        )
        rejected_pages_attempted = sum(
            page_count
            for _, levels, was_rejected, page_counts in selected
            if was_rejected
            for doc_id, page_count in page_counts.items()
            if levels.get(doc_id) == level
        )
        level_stats[level] = {
            "transactions_assigned": len(selected),
            "transactions_rejected": sum(was_rejected for _, _, was_rejected, _ in selected),
            "transaction_rejection_rate": (
                sum(was_rejected for _, _, was_rejected, _ in selected) / len(selected)
                if selected
                else 0.0
            ),
            "documents_assigned": len(assigned_doc_ids),
            "documents_accepted": len(accepted_doc_ids),
            "documents_rejected": len(assigned_doc_ids) - len(accepted_doc_ids),
            "pages_accepted": accepted_pages,
            "pages_attempted_in_rejected_transactions": rejected_pages_attempted,
        }
    sidecar_records = {}
    for transaction in accepted:
        for entry in transaction.entries:
            sidecar_path = out / "degradation" / f"{entry.doc_id}.json"
            sidecar_records[entry.doc_id] = {
                "path": sidecar_path.relative_to(out).as_posix(),
                "sha256": hashlib.sha256(sidecar_path.read_bytes()).hexdigest(),
            }
    degradation_summary = {
        "transactions_requested": count,
        "transactions_rejected": len(rejected),
        "transaction_rejection_rate": len(rejected) / count if count else 0.0,
        "by_level": level_stats,
    }
    discrepancy_summary = {
        "share": discrepancy_share,
        "injected_transactions": sum(discrepancy_counts.values()),
        "counts_by_type": discrepancy_counts,
    }
    runs[pools.split] = {
        "config": config.model_dump(mode="json"),
        "pools_version": pools.version,
        "pools_digest": pools_digest(pools),
        "templates_digest": templates_digest(),
        "font_hashes": font_hashes(fonts_dir),
        "browser_version": browser_version,
        "degradation": {
            "format_version": DEGRADATION_FORMAT_VERSION,
            "config": degradation_config.model_dump(mode="json"),
            "config_digest": config_digest(degradation_config),
            "sidecars": sidecar_records,
            "versions": {
                "pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            "stats": degradation_summary,
        },
        "discrepancy_injection": {
            "spec_version": "0.1",
            **discrepancy_summary,
        },
        "start_index": start_index,
        "requested": count,
        "accepted": len(accepted),
        "subsets": {s: sum(t.subset == s for t in accepted) for s in owned},
        "rejected": [
            {"transaction_id": r.transaction_id, "gate": r.gate, "reasons": list(r.reasons)}
            for r in rejected
        ],
    }
    _write_json(manifest_path, {"format_version": FORMAT_VERSION, "runs": runs})

    return BuildReport(
        split=pools.split,
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        separation_issues=tuple(check_separation(documents)),
        degradation_summary=degradation_summary,
        discrepancy_summary=discrepancy_summary,
    )

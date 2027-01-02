"""Build and evaluate the Gate B-synthetic development corpus only.

Evaluator truth is written separately and is never passed to the OCR or policy
interfaces. Existing G7 paths and data are read-only inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from PIL import Image

from auditmate.annotation import Annotation
from auditmate.entity_reference import Entity, LinkManifest, Registry, VerifiedLink, name_key
from auditmate.field_canon import CRITICAL_FIELDS, canonical_match, kind_of
from auditmate.gate_b_bidi import LogicalPaddleRecognizer, comparison_output, numeric_decoder_output
from auditmate.gate_b_reference_policy import TrustedContext, decide
from auditmate.gate_b_synthetic import (
    NameObservation,
    NamePair,
    RoleAllocation,
    allocate_role_names,
    allocation_preflight,
    exact_scenario_assignment,
    name_review_reasons,
    raw_lookalike_candidates,
)
from auditmate.generator.build import missing_fonts, resolve_ie_dir
from auditmate.generator.dataset import (
    AcceptedTransaction,
    Rejection,
    assign_document_templates,
    build_transaction,
    templates_digest,
)
from auditmate.generator.degradation import choose_document_level
from auditmate.generator.degrade_spec import DegradationConfig
from auditmate.generator.html_render import (
    FieldSurface,
    RenderPlan,
    build_document_html,
    surface_rng,
)
from auditmate.generator.pools import Pools, load_pools, pools_digest
from auditmate.generator.render import Renderer
from auditmate.generator.sampler import SampledTransaction, SamplerConfig, sample_transaction
from auditmate.generator.surface import SurfaceStyle, apply_digits, format_date
from auditmate.ocr_metrics import normalize_whitespace
from auditmate.synth_ocr_eval import line_box, load_splits
from auditmate.text_norm import date_candidates
from auditmate.validator import validate_annotation

DEV_ROOT = Path("data/gate_b_synthetic_dev_v1")
PARTIAL_ROOT = Path("data/gate_b_synthetic_dev_v1")
PARTIAL_HASHES = Path("data/gate_b_synthetic_dev_v1_partial_hashes.json")
MASTER_SEED = 20261228
TRANSACTION_SEED = 20261229
RENDER_SEED = 20261230
DATE_FIELDS = frozenset(
    {"po_date", "invoice_date", "due_date", "delivery_date", "requested_delivery_date"}
)
FORMATS = ("dmy", "mdy", "ymd")
SCENARIOS = (
    "canonical_control",
    "approved_alias",
    "outdated_registry_entry",
    "unknown_entity",
    "unapproved_lookalike",
    "document_master_disagreement",
)


def _seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_partial_hashes(root: Path, hash_record: Path) -> dict:
    """Verify the preserved interrupted corpus still matches its saved inventory."""
    payload = json.loads(Path(hash_record).read_text(encoding="utf-8-sig"))
    root = Path(root)
    mismatches = []
    for item in payload["files"]:
        path = root / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            mismatches.append(item["path"])
            continue
        if _sha256(path) != item["sha256"]:
            mismatches.append(item["path"])
    if mismatches:
        raise ValueError(f"preserved partial corpus changed since hashing: {mismatches[:10]}")
    return payload


def _storage_requirements(
    partial_root: Path,
    hash_record: Path,
    *,
    requested_transactions: int = 400,
    failed_doc_token: str = "d000024",
) -> tuple[dict[str, int], dict]:
    """Conservative output, cache, and temporary-space estimate from completed data."""
    payload = verify_partial_hashes(partial_root, hash_record)
    completed_bytes = sum(
        item["bytes"] for item in payload["files"] if failed_doc_token not in item["path"]
    )
    completed_txns = len(list((Path(partial_root) / "transactions").glob("*.json")))
    if completed_txns < 1:
        raise ValueError("partial corpus has no completed transactions for sizing")
    projected_corpus_bytes = math.ceil(
        completed_bytes * requested_transactions / completed_txns * 1.5
    )
    # 32 critical fields/transaction is the largest one-delivery-count envelope
    # under the current G7 field schema; 4 KiB per field covers predictions,
    # evaluator outputs, JSON overhead, and hashes with substantial slack.
    projected_ocr_bytes = requested_transactions * 32 * 4096
    temp_bytes = 4 * 1024**3
    cache_growth_bytes = 1024**3
    requirements: dict[str, int] = {}

    def add(path: Path, amount: int) -> None:
        drive = path.drive.upper()
        if not drive:
            raise ValueError(f"cannot determine storage drive for {path}")
        requirements[drive] = requirements.get(drive, 0) + amount

    # Output is added by the caller because it may be on a different drive.
    temp_path = Path(os.environ.get("TEMP", str(Path.home() / "AppData/Local/Temp")))
    add(temp_path, temp_bytes)
    cache_roots = [
        Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")),
        Path(os.environ.get("PADDLE_HOME", Path.home() / ".paddlex")),
    ]
    cache_drives = set()
    for cache_root in cache_roots:
        cache_drive = cache_root.resolve().drive.upper()
        if cache_drive:
            cache_drives.add(cache_drive)
    for cache_drive in cache_drives:
        requirements[cache_drive] = requirements.get(cache_drive, 0) + cache_growth_bytes
    sizing = {
        "partial_files": payload["file_count"],
        "partial_bytes": payload["total_bytes"],
        "completed_transactions_in_partial": completed_txns,
        "failed_transaction_doc_token_excluded": failed_doc_token,
        "completed_partial_bytes_used_for_projection": completed_bytes,
        "requested_transactions": requested_transactions,
        "projection_variability_factor": 1.5,
        "projected_corpus_bytes": projected_corpus_bytes,
        "projected_ocr_and_hash_outputs_bytes": projected_ocr_bytes,
        "temporary_space_reserve_bytes": temp_bytes,
        "cache_growth_reserve_bytes": cache_growth_bytes,
        "headroom_multiplier": 1.5,
    }
    return requirements, sizing


def _check_storage_headroom(
    requirements: dict[str, int], free_by_drive: dict[str, int], multiplier: float = 1.5
) -> dict:
    checks = {}
    failures = []
    for drive, required in sorted(requirements.items()):
        free = free_by_drive.get(drive.upper())
        minimum = math.ceil(required * multiplier)
        checks[drive.upper()] = {
            "free_bytes": free,
            "estimated_bytes": required,
            "required_with_headroom_bytes": minimum,
            "passes": free is not None and free >= minimum,
        }
        if free is None or free < minimum:
            failures.append(drive.upper())
    if failures:
        raise OSError(f"insufficient 50% storage headroom on drives: {failures}; checks={checks}")
    return checks


def storage_preflight(
    out: Path,
    *,
    partial_root: Path = PARTIAL_ROOT,
    hash_record: Path = PARTIAL_HASHES,
) -> dict:
    requirements, sizing = _storage_requirements(partial_root, hash_record)
    output_drive = Path(out).resolve().drive.upper()
    if not output_drive:
        raise ValueError(f"cannot determine output drive for {out}")
    requirements[output_drive] = (
        requirements.get(output_drive, 0) + sizing["projected_corpus_bytes"]
    )
    requirements[output_drive] += sizing["projected_ocr_and_hash_outputs_bytes"]
    free = {drive.upper(): shutil.disk_usage(Path(f"{drive}\\")).free for drive in requirements}
    return {"sizing": sizing, "drive_checks": _check_storage_headroom(requirements, free)}


def compare_completed_to_partial(
    partial_root: Path,
    hash_record: Path,
    completed_root: Path,
    *,
    failed_doc_token: str = "d000024",
) -> dict:
    """Compare every saved partial artifact except the known failed transaction."""
    payload = verify_partial_hashes(partial_root, hash_record)
    completed_root = Path(completed_root)
    compared = []
    mismatches = []
    for item in payload["files"]:
        relative = item["path"]
        if failed_doc_token in relative:
            continue
        candidate = completed_root / relative
        compared.append(relative)
        if not candidate.is_file():
            mismatches.append({"path": relative, "reason": "missing"})
        elif candidate.stat().st_size != item["bytes"]:
            mismatches.append(
                {
                    "path": relative,
                    "reason": "size",
                    "expected": item["bytes"],
                    "actual": candidate.stat().st_size,
                }
            )
        else:
            digest = _sha256(candidate)
            if digest != item["sha256"]:
                mismatches.append(
                    {
                        "path": relative,
                        "reason": "sha256",
                        "expected": item["sha256"],
                        "actual": digest,
                    }
                )
    return {
        "partial_files_total": len(payload["files"]),
        "failed_transaction_files_excluded": sum(
            failed_doc_token in item["path"] for item in payload["files"]
        ),
        "files_compared": len(compared),
        "mismatches": mismatches,
        "passed": not mismatches,
    }


def _verify_generated_corpus(root: Path, documents: dict[str, dict], accepted: list) -> dict:
    """Validate every generated document artifact before publishing completion."""
    root = Path(root)
    checked_images = 0
    checked_annotations = 0
    expected_docs = set(documents)
    for doc_id in sorted(expected_docs):
        ann_path = root / "annotations" / f"{doc_id}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"generated annotation missing: {ann_path}")
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        issues = validate_annotation(Annotation.model_validate(ann))
        if issues:
            raise ValueError(f"generated annotation failed validation: {doc_id}: {issues[:5]}")
        checked_annotations += 1
        for page in ann["pages"]:
            image_path = root / page["image"]
            if not image_path.is_file() or image_path.stat().st_size == 0:
                raise FileNotFoundError(f"generated page image missing or empty: {image_path}")
            with Image.open(image_path) as image:
                image.verify()
            checked_images += 1
        for suffix, directory in ((".html", "html"), (".pdf", "pdf")):
            artifact = root / directory / f"{doc_id}{suffix}"
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise FileNotFoundError(f"generated {directory} file missing or empty: {artifact}")
    transaction_files = list((root / "transactions").glob("*.json"))
    if len(transaction_files) != len(accepted):
        raise ValueError(
            "transaction file count does not match accepted transaction count: "
            f"{len(transaction_files)} != {len(accepted)}"
        )
    for path in transaction_files:
        json.loads(path.read_text(encoding="utf-8"))
    for relative in (
        "registry.json",
        "links.json",
        "scenario_preflight.json",
        "splits.json",
        "evaluator/transaction_truth.jsonl",
        "evaluator/field_truth.jsonl",
        "evaluator/scenario_counts.json",
        "evaluator/scenario_preflight.json",
    ):
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"required generated file missing or empty: {path}")
    return {
        "verified_annotations": checked_annotations,
        "verified_page_images": checked_images,
        "verified_transaction_files": len(transaction_files),
        "verified_document_artifacts": len(expected_docs),
    }


def _write_completion_inventory(root: Path) -> dict:
    """Inventory reproducible artifacts; raw PDF hashes belong in the run record."""
    root = Path(root)
    excluded = {"files.sha256.json", "manifest.json"}
    records = []
    for path in sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name not in excluded and p.suffix.lower() != ".pdf"
    ):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    inventory = {"algorithm": "sha256", "file_count": len(records), "files": records}
    inventory_path = root / "files.sha256.json"
    _write_json(inventory_path, inventory)
    reread = json.loads(inventory_path.read_text(encoding="utf-8"))
    for item in reread["files"]:
        path = root / item["path"]
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or _sha256(path) != item["sha256"]
        ):
            raise ValueError(f"generated file failed post-write verification: {item['path']}")
    return {
        "path": "files.sha256.json",
        "sha256": _sha256(inventory_path),
        "file_count": len(records),
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class SupplierDateProfile:
    convention: str
    registry_format: str | None
    metadata_status: str


@dataclass(frozen=True)
class IdentityUse:
    scenario: str
    expected_id: str
    printed_id: str
    printed_ar: str
    printed_en: str
    expected_pair: NamePair
    date_source_id: str | None = None

    def surface(self, language: str) -> str:
        return self.printed_ar if language == "ar" else self.printed_en


@dataclass(frozen=True)
class InferenceFieldCrop:
    """Policy-facing crop metadata; contains no label, surface, or canonical value."""

    key: str
    doc_id: str
    field: str
    kind: str
    image: Image.Image


def _iter_inference_fields(root: Path, doc_ids: list[str], splits: dict[str, dict]):
    """Crop every critical annotation, including fields spanning more than one line."""
    for doc_id in doc_ids:
        if doc_id not in splits:
            raise ValueError(f"document missing from split manifest: {doc_id}")
        ann_path = root / "annotations" / f"{doc_id}.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        words = {word["id"]: word for word in ann["words"]}
        pages = {page["page"]: root / page["image"] for page in ann["pages"]}
        cache = {}
        for field in CRITICAL_FIELDS:
            field_data = ann["fields"].get(field)
            if field_data is None:
                continue
            members = [words[word_id] for word_id in field_data["word_ids"] if word_id in words]
            if not members or len(members) != len(field_data["word_ids"]):
                raise ValueError(f"critical field has missing word geometry: {doc_id}#{field}")
            if len({word["page"] for word in members}) != 1:
                raise ValueError(f"critical field crosses a page boundary: {doc_id}#{field}")
            page = members[0]["page"]
            if page not in cache:
                with Image.open(pages[page]) as opened:
                    opened.load()
                    cache[page] = opened.copy()
            crop = cache[page].crop(line_box(members, cache[page].size, pad=6))
            yield InferenceFieldCrop(
                key=f"{doc_id}#{field}",
                doc_id=doc_id,
                field=field,
                kind=kind_of(field),
                image=crop,
            )


def _largest_remainder(total: int, rates: dict[str, float]) -> dict[str, int]:
    raw = {key: total * rate for key, rate in rates.items()}
    result = {key: math.floor(value) for key, value in raw.items()}
    left = total - sum(result.values())
    order = sorted(rates, key=lambda key: (-(raw[key] - result[key]), key))
    for key in order[:left]:
        result[key] += 1
    return result


def _pair_equal(left: NamePair, right: NamePair) -> bool:
    return left.key == right.key


def _entity_id(corpus: str, role: str, index: int) -> str:
    return f"{corpus}_{role}_{index:02d}"


def _brand_key(pair: NamePair) -> tuple[str, str]:
    return name_key(pair.brand_arabic), name_key(pair.brand_english)


def _date_profiles(entity_ids: list[str], seed: int) -> dict[str, SupplierDateProfile]:
    """Assign 10 each of DMY/MDY/YMD and exact 24/5/1 metadata states."""
    if len(entity_ids) != 30:
        raise ValueError("the supplier registry must have exactly 30 records")
    rng = random.Random(seed)
    conventions = list(FORMATS * 10)
    rng.shuffle(conventions)
    by_format = {fmt: [i for i, value in enumerate(conventions) if value == fmt] for fmt in FORMATS}
    correct = {i for fmt in FORMATS for i in by_format[fmt][:8]}
    remaining = [i for i in range(30) if i not in correct]
    wrong_index = rng.choice(remaining)
    missing = set(remaining) - {wrong_index}
    profiles = {}
    for i, entity in enumerate(entity_ids):
        convention = conventions[i]
        if i in correct:
            recorded, status = convention, "correct_explicit"
        elif i in missing:
            recorded, status = None, "missing"
        else:
            recorded = next(fmt for fmt in FORMATS if fmt != convention)
            status = "wrong_explicit"
        profiles[entity] = SupplierDateProfile(convention, recorded, status)
    counts = Counter(profile.metadata_status for profile in profiles.values())
    if counts != {"correct_explicit": 24, "missing": 5, "wrong_explicit": 1}:
        raise AssertionError(f"unexpected date metadata counts: {counts}")
    if Counter(profiles[e].convention for e in entity_ids) != {fmt: 10 for fmt in FORMATS}:
        raise AssertionError("supplier conventions are not balanced")
    return profiles


def _alias_map(
    allocation: RoleAllocation, registry_pairs: list[NamePair]
) -> dict[int, tuple[str, str]]:
    output = {}
    for alias in allocation.aliases:
        key = name_key(alias[0]), name_key(alias[1])
        matches = [i for i, pair in enumerate(registry_pairs) if _brand_key(pair) == key]
        if len(matches) != 1:
            raise ValueError("approved alias brand does not map to exactly one registry entity")
        output[matches[0]] = alias
    if len(output) != 10:
        raise ValueError("expected ten uniquely branded alias entities")
    return output


def _selected_lookalikes(
    role: str,
    allocation: RoleAllocation,
    all_allocations: dict[str, object],
    corpus: str,
) -> list[tuple[int, str, str]]:
    blocked = set()
    role_allocation = all_allocations[role]
    for corpus_allocation in (role_allocation.development, role_allocation.final):
        for pair in corpus_allocation.all_composed:
            blocked.update((name_key(pair.arabic), name_key(pair.english)))
        for ar, en in corpus_allocation.aliases:
            blocked.update((name_key(ar), name_key(en)))
    selected, selected_keys = [], set()
    for index, pair in enumerate(allocation.registry):
        for arabic, english in raw_lookalike_candidates(pair):
            keys = name_key(arabic), name_key(english)
            if keys[0] in blocked or keys[1] in blocked or keys in selected_keys:
                continue
            selected.append((index, arabic, english))
            selected_keys.add(keys)
            blocked.update(keys)
            if len(selected) == 20:
                return selected
    raise ValueError(f"only {len(selected)} collision-free {role} lookalikes for {corpus}")


def _build_master(pools: Pools) -> tuple[Registry, dict[str, list[NamePair]], dict[str, dict]]:
    allocations = {role: allocate_role_names(pools, role) for role in ("supplier", "customer")}
    role_pairs = {
        role: list(allocations[role].development.registry) for role in ("supplier", "customer")
    }
    supplier_ids = [_entity_id("dev", "supplier", i) for i in range(30)]
    profiles = _date_profiles(supplier_ids, _seed(MASTER_SEED, "supplier-date-profiles"))
    entities = []
    alias_indexes = {
        role: _alias_map(allocations[role].development, role_pairs[role])
        for role in ("supplier", "customer")
    }
    for role in ("supplier", "customer"):
        for i, pair in enumerate(role_pairs[role]):
            aliases = alias_indexes[role].get(i)
            profile = profiles.get(_entity_id("dev", role, i))
            entities.append(
                Entity(
                    entity_id=_entity_id("dev", role, i),
                    role=role,
                    canonical_ar=pair.arabic,
                    canonical_en=pair.english,
                    approved_aliases=aliases or (),
                    date_format=profile.registry_format if profile else None,
                    provenance=(
                        f"G7 train-side entity_words pool {pools.version}; synthetic master seed "
                        f"{MASTER_SEED}; no evaluation labels used"
                    ),
                )
            )
    registry = Registry(
        version="gate-b-synthetic-dev-v1-master-v1",
        provenance=f"G7 train-side pools {pools.version}; seed={MASTER_SEED}",
        entities=tuple(entities),
    )
    return registry, role_pairs, allocations


def _identity_plan(
    role: str,
    allocation: RoleAllocation,
    registry_pairs: list[NamePair],
    allocations: dict[str, object],
    supplier_profiles: dict[str, SupplierDateProfile] | None,
    seed: int,
) -> list[IdentityUse]:
    scenarios = exact_scenario_assignment(seed)
    rng = random.Random(_seed(seed, f"{role}-identity-entities"))
    aliases = _alias_map(allocation, registry_pairs)
    lookalikes = _selected_lookalikes(role, allocation, allocations, "development")
    outdated_ids = [
        next(i for i, pair in enumerate(registry_pairs) if _pair_equal(pair, old))
        for old, _current in allocation.outdated
    ]
    assignments: list[IdentityUse] = []
    counters = Counter()
    for scenario in scenarios:
        index = counters[scenario]
        counters[scenario] += 1
        if scenario == "canonical_control":
            i = rng.randrange(30)
            pair = registry_pairs[i]
            entity_id = _entity_id("dev", role, i)
            assignment = IdentityUse(
                scenario, entity_id, entity_id, pair.arabic, pair.english, pair
            )
        elif scenario == "approved_alias":
            choices = sorted(aliases)
            i = choices[index % len(choices)]
            pair = registry_pairs[i]
            alias = aliases[i]
            entity_id = _entity_id("dev", role, i)
            assignment = IdentityUse(scenario, entity_id, entity_id, alias[0], alias[1], pair)
        elif scenario == "outdated_registry_entry":
            i = outdated_ids[index]
            old, current = allocation.outdated[index]
            entity_id = _entity_id("dev", role, i)
            assignment = IdentityUse(
                scenario, entity_id, entity_id, current.arabic, current.english, old
            )
        elif scenario == "unknown_entity":
            pair = allocation.unknown[index]
            hidden_id = f"dev_{role}_unknown_{index:02d}"
            assignment = IdentityUse(
                scenario, hidden_id, hidden_id, pair.arabic, pair.english, pair
            )
        elif scenario == "unapproved_lookalike":
            i, arabic, english = lookalikes[index]
            pair = registry_pairs[i]
            entity_id = _entity_id("dev", role, i)
            assignment = IdentityUse(scenario, entity_id, entity_id, arabic, english, pair)
        else:
            expected_i = rng.randrange(30)
            printed_i = rng.randrange(29)
            if printed_i >= expected_i:
                printed_i += 1
            expected = registry_pairs[expected_i]
            printed = registry_pairs[printed_i]
            assignment = IdentityUse(
                scenario,
                _entity_id("dev", role, expected_i),
                _entity_id("dev", role, printed_i),
                printed.arabic,
                printed.english,
                expected,
            )
        if role == "supplier" and supplier_profiles is not None:
            assignment = replace(assignment, date_source_id=assignment.printed_id)
        assignments.append(assignment)
    if Counter(scenarios) != Counter(
        {
            "canonical_control": 240,
            "approved_alias": 60,
            "outdated_registry_entry": 20,
            "unknown_entity": 20,
            "unapproved_lookalike": 20,
            "document_master_disagreement": 40,
        }
    ):
        raise AssertionError("role scenarios do not match the protocol")
    return assignments


def _format_for_assignment(
    assignment: IdentityUse,
    supplier_profiles: dict[str, SupplierDateProfile],
    unknown_profiles: dict[str, SupplierDateProfile],
) -> str:
    profile = supplier_profiles.get(assignment.date_source_id or "") or unknown_profiles.get(
        assignment.date_source_id or ""
    )
    if profile is None:
        raise ValueError(
            f"no independently assigned supplier format for {assignment.date_source_id}"
        )
    return profile.convention


def _mdy_surface(value: date, style: SurfaceStyle, rng: random.Random) -> str:
    separator = rng.choice(("/", "-", "."))
    surface = f"{value.month:02d}{separator}{value.day:02d}{separator}{value.year}"
    return apply_digits(surface, style, rng)


def apply_supplier_date_format(plan: RenderPlan, convention: str, seed: int) -> RenderPlan:
    """Apply the Gate B-synthetic-only numeric supplier date formatting override."""
    if convention not in FORMATS:
        raise ValueError(f"unsupported supplier convention {convention!r}")
    style = replace(plan.style, date_format=convention)
    fields = dict(plan.fields)
    words = list(plan.words)
    html_text = plan.html
    by_id = {word.id: index for index, word in enumerate(words)}
    for field_name in sorted(DATE_FIELDS.intersection(fields)):
        rng = surface_rng(_seed(seed, f"supplier-date-surfaces:{field_name}"), plan.doc_id)
        field = fields[field_name]
        parsed = date.fromisoformat(field.value)
        surface = (
            _mdy_surface(parsed, style, rng)
            if convention == "mdy"
            else format_date(parsed, style, rng)
        )
        tokens = surface.split()
        if len(tokens) != len(field.word_ids):
            raise ValueError(f"date override changed token count for {plan.doc_id}#{field_name}")
        for word_id, token in zip(field.word_ids, tokens, strict=True):
            words[by_id[word_id]] = replace(words[by_id[word_id]], text=token)
            pattern = rf'(<span class="w" data-id="{re.escape(word_id)}">).*?(</span>)'
            html_text, count = re.subn(
                pattern,
                lambda match, token=token: match.group(1) + html.escape(token) + match.group(2),
                html_text,
                count=1,
            )
            if count != 1:
                raise ValueError(f"render plan omitted date word {word_id}")
        fields[field_name] = FieldSurface(field.value, surface, field.word_ids)
    return replace(plan, html=html_text, words=tuple(words), fields=fields, style=style)


class DateOverrideRenderer:
    """Delegate browser work while applying only Gate B-synthetic date formatting."""

    def __init__(self, renderer: Renderer, conventions: dict[str, str], seed: int):
        self.renderer = renderer
        self.conventions = conventions
        self.seed = seed
        self.plans: dict[str, RenderPlan] = {}

    def render(self, plan: RenderPlan, out_dir: Path):
        transformed = apply_supplier_date_format(plan, self.conventions[plan.doc_id], self.seed)
        self.plans[plan.doc_id] = transformed
        return self.renderer.render(transformed, out_dir)


def _patch_annotations(root: Path, plans: dict[str, RenderPlan]) -> None:
    """Persist the exact surfaces used by the browser; validate before returning."""
    for doc_id, plan in plans.items():
        path = root / "annotations" / f"{doc_id}.json"
        annotation = Annotation.model_validate_json(path.read_text(encoding="utf-8"))
        for name in DATE_FIELDS.intersection(annotation.fields):
            rendered = plan.fields[name]
            annotation.fields[name].surface = rendered.surface
            words = {word.id: word for word in plan.words}
            for word_id in rendered.word_ids:
                annotation.words[
                    next(i for i, word in enumerate(annotation.words) if word.id == word_id)
                ].text = words[word_id].text
        annotation.meta.date_format = plan.style.date_format
        issues = validate_annotation(annotation)
        if issues:
            raise ValueError(f"date-format annotation invalid for {doc_id}: {issues[:3]}")
        path.write_text(annotation.model_dump_json(indent=1) + "\n", encoding="utf-8")


def _replace_sampled_identity(
    sampled: SampledTransaction,
    supplier: IdentityUse,
    customer: IdentityUse,
) -> SampledTransaction:
    documents = {}
    for doc_id, content in sampled.documents.items():
        vendor = content.vendor.model_copy(
            update={"name": supplier.surface(content.vendor.language)}
        )
        buyer = content.buyer.model_copy(update={"name": customer.surface(content.buyer.language)})
        documents[doc_id] = content.model_copy(
            update={"vendor": vendor, "buyer": buyer, "date_format": "dmy"}
        )
    expected = supplier.expected_pair
    transaction = sampled.transaction.model_copy(
        update={
            "vendor": sampled.transaction.vendor.model_copy(
                update={"name": expected.english, "aliases": [expected.arabic]}
            )
        }
    )
    return replace(sampled, transaction=transaction, documents=documents)


def _assign_links(
    sampled: list[SampledTransaction],
    supplier_uses: list[IdentityUse],
    customer_uses: list[IdentityUse],
    seed: int,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    doc_ids = [ref.doc_id for txn in sampled for ref in txn.transaction.documents]
    counts = _largest_remainder(len(doc_ids), {"correct": 0.90, "missing": 0.05, "wrong": 0.05})
    statuses = [name for name, count in counts.items() for _ in range(count)]
    rng = random.Random(seed)
    rng.shuffle(statuses)
    doc_status = dict(zip(doc_ids, statuses, strict=True))
    known_pairs = [
        (sup.expected_id, cus.expected_id)
        for sup, cus in zip(supplier_uses, customer_uses, strict=True)
        if re.fullmatch(r"dev_supplier_\d{2}", sup.expected_id)
        and re.fullmatch(r"dev_customer_\d{2}", cus.expected_id)
    ]
    links, statuses_out = {}, {}
    cursor = 0
    for txn, supplier, customer in zip(sampled, supplier_uses, customer_uses, strict=True):
        correct_pair = (supplier.expected_id, customer.expected_id)
        for ref in txn.transaction.documents:
            status = doc_status[ref.doc_id]
            statuses_out[ref.doc_id] = status
            if status == "missing":
                cursor += 1
                continue
            pair = correct_pair
            if status == "wrong":
                options = [candidate for candidate in known_pairs if candidate != correct_pair]
                if not options:
                    raise ValueError("no independent valid entity pair available for wrong link")
                pair = rng.choice(options)
            links[ref.doc_id] = {"supplier_id": pair[0], "customer_id": pair[1]}
            cursor += 1
    return links, statuses_out


def _scenario_truth(
    txn_id: str,
    supplier: IdentityUse,
    customer: IdentityUse,
    supplier_profiles: dict[str, SupplierDateProfile],
    unknown_profiles: dict[str, SupplierDateProfile],
) -> dict:
    return {
        "transaction_id": txn_id,
        "supplier": {
            "scenario": supplier.scenario,
            "expected_entity_id": supplier.expected_id,
            "printed_entity_id": supplier.printed_id,
            "printed_ar": supplier.printed_ar,
            "printed_en": supplier.printed_en,
            "date_source_id": supplier.date_source_id,
            "date_convention": _format_for_assignment(
                supplier, supplier_profiles, unknown_profiles
            ),
        },
        "customer": {
            "scenario": customer.scenario,
            "expected_entity_id": customer.expected_id,
            "printed_entity_id": customer.printed_id,
            "printed_ar": customer.printed_ar,
            "printed_en": customer.printed_en,
        },
    }


def _planned_review_floor(
    sampled: list[SampledTransaction],
    supplier_uses: list[IdentityUse],
    customer_uses: list[IdentityUse],
    link_status: dict[str, str],
    fonts_uri: str,
) -> dict:
    """Count challenge/link-forced name reviews against actual G7 render plans."""
    challenge_scenarios = {
        "outdated_registry_entry",
        "unknown_entity",
        "unapproved_lookalike",
        "document_master_disagreement",
    }
    total_critical = 0
    challenge_fields, missing_link_fields = set(), set()
    for index, transaction in enumerate(sampled):
        templates = assign_document_templates(transaction, RENDER_SEED)
        for doc_id, content in transaction.documents.items():
            plan = build_document_html(content, templates[doc_id], fonts_uri, RENDER_SEED)
            fields = set(plan.fields) & set(CRITICAL_FIELDS)
            total_critical += len(fields)
            if supplier_uses[index].scenario in challenge_scenarios and "vendor_name" in fields:
                challenge_fields.add(f"{doc_id}#vendor_name")
            if customer_uses[index].scenario in challenge_scenarios and "buyer_name" in fields:
                challenge_fields.add(f"{doc_id}#buyer_name")
            if link_status[doc_id] == "missing":
                for name in ("vendor_name", "buyer_name"):
                    if name in fields:
                        missing_link_fields.add(f"{doc_id}#{name}")
    forced_fields = challenge_fields | missing_link_fields
    return {
        "planned_critical_fields": total_critical,
        "challenge_forced_name_fields": len(challenge_fields),
        "missing_link_forced_name_fields": len(missing_link_fields),
        "challenge_and_missing_link_overlap": len(challenge_fields & missing_link_fields),
        "unique_forced_review_fields": len(forced_fields),
        "minimum_forced_review_rate": len(forced_fields) / total_critical
        if total_critical
        else None,
        "method": (
            "unique vendor_name/buyer_name fields forced by identity challenge or missing "
            "document link; render-plan critical-field denominator"
        ),
    }


def generate_development(
    out: Path = DEV_ROOT,
    *,
    fonts_dir: Path = Path("assets/fonts"),
    ie_dir: Path = Path("data/pools"),
) -> dict:
    """Generate only the approved 400-transaction development corpus."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    storage = storage_preflight(out)
    pools = load_pools("dev", resolve_ie_dir(ie_dir, "dev"))
    preflight = allocation_preflight(pools)
    if missing_fonts(fonts_dir, "dev"):
        raise FileNotFoundError(f"missing G7 development fonts under {fonts_dir}")
    out.mkdir(parents=True, exist_ok=False)

    registry, role_pairs, allocations = _build_master(pools)
    supplier_ids = [_entity_id("dev", "supplier", i) for i in range(30)]
    supplier_profiles = _date_profiles(supplier_ids, _seed(MASTER_SEED, "supplier-date-profiles"))
    unknown_ids = [f"dev_supplier_unknown_{i:02d}" for i in range(20)]
    unknown_formats = list(FORMATS * 6 + FORMATS[:2])
    random.Random(_seed(MASTER_SEED, "unknown-supplier-date-profiles")).shuffle(unknown_formats)
    unknown_profiles = {
        entity_id: SupplierDateProfile(fmt, None, "not_in_registry")
        for entity_id, fmt in zip(unknown_ids, unknown_formats, strict=True)
    }
    _write_json(out / "registry.json", registry.model_dump(mode="json"))
    registry_hash = _sha256(out / "registry.json")

    supplier_uses = _identity_plan(
        "supplier",
        allocations["supplier"].development,
        role_pairs["supplier"],
        allocations,
        supplier_profiles,
        _seed(MASTER_SEED, "supplier-scenarios"),
    )
    customer_uses = _identity_plan(
        "customer",
        allocations["customer"].development,
        role_pairs["customer"],
        allocations,
        None,
        _seed(MASTER_SEED, "customer-scenarios"),
    )
    config = SamplerConfig(master_seed=TRANSACTION_SEED, long_document_probability=0.15)
    sampled = [sample_transaction(i, config, pools) for i in range(400)]
    sampled = [
        _replace_sampled_identity(
            txn,
            supplier_uses[i],
            customer_uses[i],
        )
        for i, txn in enumerate(sampled)
    ]
    links, link_status = _assign_links(
        sampled,
        supplier_uses,
        customer_uses,
        _seed(MASTER_SEED, "document-links"),
    )
    planned_floor = _planned_review_floor(
        sampled,
        supplier_uses,
        customer_uses,
        link_status,
        fonts_dir.resolve().as_uri(),
    )
    _write_json(out / "scenario_preflight.json", planned_floor)
    link_payload = LinkManifest(
        version="gate-b-synthetic-dev-v1-links-v1",
        registry_sha256=registry_hash,
        documents={
            doc_id: VerifiedLink(**value, provenance="synthetic independent upstream assignment")
            for doc_id, value in links.items()
        },
    )
    _write_json(out / "links.json", link_payload.model_dump(mode="json"))
    link_hash = _sha256(out / "links.json")

    degradation = DegradationConfig()
    accepted: list[AcceptedTransaction] = []
    rejected: list[Rejection] = []
    date_conventions = {}
    truth_by_txn = {}
    fonts_uri = fonts_dir.resolve().as_uri()
    with Renderer() as browser:
        browser_version = browser.browser_version
        for index, source in enumerate(sampled):
            transaction_id = source.transaction.transaction_id
            supplier, customer = supplier_uses[index], customer_uses[index]
            convention = _format_for_assignment(supplier, supplier_profiles, unknown_profiles)
            templates = assign_document_templates(source, RENDER_SEED)
            date_conventions.update({doc_id: convention for doc_id in templates})
            adapter = DateOverrideRenderer(browser, date_conventions, RENDER_SEED)
            levels = {
                ref.doc_id: choose_document_level(degradation, RENDER_SEED, ref.doc_id)
                for ref in source.transaction.documents
            }
            result = build_transaction(
                source,
                renderer=adapter,
                out_dir=out,
                fonts_uri=fonts_uri,
                master_seed=RENDER_SEED,
                degradation_config=degradation,
                degradation_levels=levels,
            )
            if isinstance(result, Rejection):
                rejected.append(result)
                continue
            _patch_annotations(out, adapter.plans)
            accepted.append(result)
            truth_by_txn[transaction_id] = _scenario_truth(
                transaction_id, supplier, customer, supplier_profiles, unknown_profiles
            )

    documents = {}
    for item in accepted:
        for entry in item.entries:
            documents[entry.doc_id] = {
                **entry.as_json(),
                "split": "dev",
                "template_id": entry.template_id,
                "font_id": entry.font_id,
            }
    _write_json(out / "splits.json", {"documents": documents})
    truth_path = out / "evaluator" / "transaction_truth.jsonl"
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    with truth_path.open("x", encoding="utf-8") as file:
        for transaction_id in sorted(truth_by_txn):
            file.write(json.dumps(truth_by_txn[transaction_id], ensure_ascii=False) + "\n")
    field_truth = _critical_truth(out, truth_path)
    with (out / "evaluator" / "field_truth.jsonl").open("x", encoding="utf-8") as file:
        for key in sorted(field_truth):
            file.write(json.dumps(field_truth[key], ensure_ascii=False) + "\n")

    scenario_counts = {
        role: dict(Counter(use.scenario for use in uses))
        for role, uses in (("supplier", supplier_uses), ("customer", customer_uses))
    }
    link_counts = dict(Counter(link_status.values()))
    realized_scenarios = {
        role: dict(Counter(item[role]["scenario"] for item in truth_by_txn.values()))
        for role in ("supplier", "customer")
    }
    realized_link_counts = Counter(
        link_status[doc_id] for doc_id in documents if doc_id in link_status
    )
    date_counts = dict(Counter(profile.metadata_status for profile in supplier_profiles.values()))
    scenario_report = {
        "scenario_counts_requested": scenario_counts,
        "scenario_counts_realized": realized_scenarios,
        "link_counts_requested": link_counts,
        "link_counts_realized": dict(realized_link_counts),
        "supplier_date_metadata_counts": date_counts,
        "supplier_convention_counts": dict(
            Counter(profile.convention for profile in supplier_profiles.values())
        ),
    }
    _write_json(out / "evaluator" / "scenario_counts.json", scenario_report)
    report = {
        "corpus": "gate_b_synthetic_dev_v1",
        "status": "development only; no freeze or final corpus generated",
        "requested_transactions": 400,
        "accepted_transactions": len(accepted),
        "rejected_transactions": len(rejected),
        "rejections": [
            {"transaction_id": x.transaction_id, "gate": x.gate, "reasons": list(x.reasons)}
            for x in rejected
        ],
        "documents": len(documents),
        "pages": sum(sum(item.page_counts.values()) for item in accepted),
        "pool_preflight": preflight,
        "seeds": {
            "master": MASTER_SEED,
            "transaction_content": TRANSACTION_SEED,
            "render_degradation": RENDER_SEED,
            "stream_derivation": "first 8 bytes SHA-256(seed + ':' + stream label), big-endian",
        },
        "configuration": {
            "sampler": config.model_dump(mode="json"),
            "date_format_exception": {
                "formats": list(FORMATS),
                "textual_rate": 0,
                "mdy_supported_by_g7_train_config": False,
                "scope": "Gate B-synthetic generator only",
            },
            "degradation": degradation.model_dump(mode="json"),
            "pool_version": pools.version,
            "pool_sha256": pools_digest(pools),
            "templates_sha256": templates_digest(),
            "font_hashes": {
                p.relative_to(fonts_dir).as_posix(): _sha256(p)
                for p in sorted(fonts_dir.rglob("*"))
                if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}
            },
            "browser_version": browser_version,
            "registry_sha256": registry_hash,
            "link_manifest_sha256": link_hash,
        },
    }
    _write_json(out / "evaluator" / "scenario_preflight.json", planned_floor)
    verification = _verify_generated_corpus(out, documents, accepted)
    inventory = _write_completion_inventory(out)
    report["completion_verification"] = verification
    report["file_inventory"] = inventory
    _write_json(out / "manifest.json", report)
    # Completion is published last. Verify the manifest itself is readable and
    # points at the exact inventory written immediately before it.
    completed = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if completed.get("file_inventory") != inventory:
        raise ValueError("completion manifest failed post-write verification")
    return {**report, "storage_preflight": storage}


def _critical_truth(root: Path, truth_path: Path) -> dict[str, dict]:
    truth_rows = (json.loads(line) for line in truth_path.read_text(encoding="utf-8").splitlines())
    transaction_truth = {row["transaction_id"]: row for row in truth_rows}
    truth = {}
    for doc_id, meta in load_splits(root).items():
        ann = json.loads((root / "annotations" / f"{doc_id}.json").read_text(encoding="utf-8"))
        role_truth = transaction_truth[meta["transaction_id"]]
        role = "supplier" if "vendor_name" in ann["fields"] else "customer"
        for field in CRITICAL_FIELDS:
            if field not in ann["fields"]:
                continue
            value = ann["fields"][field]
            record = {
                "key": f"{doc_id}#{field}",
                "doc_id": doc_id,
                "transaction_id": meta["transaction_id"],
                "field": field,
                "kind": kind_of(field),
                "surface": value["surface"],
                "value": value["value"],
                "scenario": role_truth[role]["scenario"],
            }
            if field == "vendor_name":
                record.update(
                    expected_entity_id=role_truth["supplier"]["expected_entity_id"],
                    printed_entity_id=role_truth["supplier"]["printed_entity_id"],
                    printed_identity=value["surface"],
                    true_date_format=role_truth["supplier"]["date_convention"],
                )
            elif field == "buyer_name":
                record.update(
                    expected_entity_id=role_truth["customer"]["expected_entity_id"],
                    printed_entity_id=role_truth["customer"]["printed_entity_id"],
                    printed_identity=value["surface"],
                )
            if kind_of(field) == "date":
                record["true_date_format"] = role_truth["supplier"]["date_convention"]
            truth[record["key"]] = record
    return truth


def _correct(row: dict, prediction: str, resolved_id: str | None = None) -> bool:
    if row["kind"] == "name":
        return (
            name_key(prediction) == name_key(row["printed_identity"])
            and resolved_id == row["expected_entity_id"]
        )
    if row["kind"] == "date":
        expected = date.fromisoformat(row["value"])
        return date_candidates(prediction, row["true_date_format"]) == {expected}
    return canonical_match(row["field"], prediction, row["value"], row["surface"])[0]


def evaluate_development(
    root: Path = DEV_ROOT,
    *,
    model_dir: Path = Path("data/gate_b_full_train_v2/inference"),
    resume: bool = False,
) -> dict:
    """Run the current field route and conservative policy once on development."""
    from auditmate.ocr_engines import SuryaLineRecognizer

    root, model_dir = Path(root), Path(model_dir)
    out = root / "evaluation_v1"
    if out.exists() and not resume:
        raise FileExistsError(out)
    if resume and (out / "report.json").exists():
        raise FileExistsError(out / "report.json")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("corpus") != "gate_b_synthetic_dev_v1":
        raise ValueError("evaluation accepts only gate_b_synthetic_dev_v1")
    inventory_meta = manifest.get("file_inventory", {})
    inventory_path = root / inventory_meta.get("path", "files.sha256.json")
    if not inventory_path.is_file() or _sha256(inventory_path) != inventory_meta.get("sha256"):
        raise ValueError("development corpus completion inventory is missing or changed")
    registry, registry_hash = (
        Registry.model_validate_json((root / "registry.json").read_text(encoding="utf-8")),
        _sha256(root / "registry.json"),
    )
    links_payload = LinkManifest.model_validate_json(
        (root / "links.json").read_text(encoding="utf-8")
    )
    if links_payload.registry_sha256 != registry_hash:
        raise ValueError("link manifest registry hash mismatch")
    docs = sorted(load_splits(root))
    if not docs:
        raise ValueError("development corpus has no accepted documents")

    # Model construction and first model access are reported separately from fields.
    initialization_start = time.perf_counter()
    fine = LogicalPaddleRecognizer(model_dir)
    pretrained = LogicalPaddleRecognizer()
    surya = SuryaLineRecognizer()
    fine_predictor = fine.model.paddlex_predictor
    pretrained_predictor = pretrained.model.paddlex_predictor
    surya_manager = surya._get_manager()
    if not (fine_predictor and pretrained_predictor and surya_manager):
        raise RuntimeError("one or more OCR engines did not initialize")
    initialization_ms = (time.perf_counter() - initialization_start) * 1000

    splits = load_splits(root)
    crop_iter = iter(_iter_inference_fields(root, docs, splits))
    out.mkdir(exist_ok=resume)
    decisions_path = out / "decisions.jsonl"
    rows, elapsed = [], []
    if resume and decisions_path.exists():
        with decisions_path.open(encoding="utf-8") as file:
            for line in file:
                stored = json.loads(line)
                elapsed.append(stored.pop("elapsed_seconds"))
                rows.append(stored)
        if len({row["key"] for row in rows}) != len(rows):
            raise ValueError("duplicate saved decisions")
    completed_count = len(rows)
    run_start = time.perf_counter()
    with decisions_path.open("a" if resume else "x", encoding="utf-8") as file:
        while True:
            field_start = time.perf_counter()
            try:
                crop = next(crop_iter)
            except StopIteration:
                break
            if completed_count:
                if crop.key != rows[len(rows) - completed_count]["key"]:
                    raise ValueError("saved decisions do not match corpus order")
                completed_count -= 1
                continue
            model_error = ""
            try:
                if crop.kind == "name":
                    prediction = surya.recognize(crop.image)
                    confidence = surya.last_confidence
                else:
                    recognizer = pretrained if crop.kind == "id" else fine
                    decoder, public, confidence = recognizer.recognize_scored(crop.image)
                    prediction = (
                        comparison_output(
                            model="full" if recognizer is fine else "pretrained",
                            decoder=decoder,
                            public=public,
                        )
                        if crop.kind == "currency"
                        else numeric_decoder_output(decoder)
                        if crop.kind in {"date", "id"}
                        else public
                    )
            except Exception as error:
                prediction = ""
                confidence = float("nan")
                model_error = f"{type(error).__name__}: {error}"
            row = {
                "key": crop.key,
                "doc_id": crop.doc_id,
                "transaction_id": splits[crop.doc_id]["transaction_id"],
                "field": crop.field,
                "kind": crop.kind,
                "prediction": normalize_whitespace(prediction),
                "confidence": float(confidence) if confidence is not None else 0.0,
                "model_error": model_error,
            }
            link = links_payload.documents.get(crop.doc_id)
            context = TrustedContext(
                supplier_id=link.supplier_id if link else None,
                customer_id=link.customer_id if link else None,
                transaction_reference=link.transaction_reference if link else None,
            )
            reasons = (
                name_review_reasons(NameObservation.from_mapping(row), {}, registry, context)
                if crop.kind == "name"
                else decide(row, {}, registry, context)
            )
            if crop.kind == "name" and link is None:
                reasons.append("missing_verified_link")
            row["reasons"] = sorted(set(reasons))
            row["decision"] = "review" if row["reasons"] else "accept"
            duration = time.perf_counter() - field_start
            rows.append(row)
            elapsed.append(duration)
            stored = {**row, "elapsed_seconds": duration}
            if not math.isfinite(stored["confidence"]):
                stored["confidence"] = None
            file.write(json.dumps(stored, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            if len(rows) % 100 == 0:
                print(f"Development evaluation: {len(rows)} fields saved", flush=True)
    if completed_count:
        raise ValueError("saved decisions exceed corpus fields")
    wall_seconds = time.perf_counter() - run_start

    # Evaluator-only files are opened only after every engine and policy decision is done.
    truth = {
        row["key"]: row
        for row in (
            json.loads(line)
            for line in (root / "evaluator" / "field_truth.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    }
    scenario_report = json.loads(
        (root / "evaluator" / "scenario_counts.json").read_text(encoding="utf-8")
    )
    if {row["key"] for row in rows} != set(truth):
        raise ValueError("OCR rows and evaluator truth fields differ")
    cause_counts = Counter()
    cause_by_field = defaultdict(Counter)
    field_counts = defaultdict(Counter)
    wrong_accepts = 0
    false_rejections = 0
    silent_by_field = Counter()
    for row in rows:
        expected = truth[row["key"]]
        resolved_id = None
        if row["kind"] == "name":
            role = "supplier" if row["field"] == "vendor_name" else "customer"
            resolved_id = registry.match(row["prediction"], role)
        correct = _correct(expected, row["prediction"], resolved_id)
        reviewed = row["decision"] == "review"
        field_counts[row["field"]]["fields"] += 1
        field_counts[row["field"]]["reviewed"] += int(reviewed)
        field_counts[row["field"]]["false_rejections"] += int(reviewed and correct)
        false_rejections += int(reviewed and correct)
        if reviewed:
            if row["doc_id"] not in links_payload.documents and row["kind"] == "name":
                cause = "missing links"
            elif row["kind"] == "name" and expected["scenario"] in {
                "outdated_registry_entry",
                "unknown_entity",
                "unapproved_lookalike",
                "document_master_disagreement",
            }:
                cause = "forced challenge cases"
            elif row["kind"] == "date":
                cause = "dates"
            elif row["kind"] == "id" and "id_format" in row["reasons"]:
                cause = "IDs"
            elif (
                any(
                    reason in row["reasons"]
                    for reason in ("low_or_invalid_confidence", "empty", "model_error")
                )
                or row["model_error"]
            ):
                cause = "OCR disagreement/confidence"
            else:
                cause = "other"
            cause_counts[cause] += 1
            cause_by_field[row["field"]][cause] += 1
        else:
            field_counts[row["field"]]["accepted"] += 1
            if not correct:
                wrong_accepts += 1
                silent_by_field[row["field"]] += 1
                field_counts[row["field"]]["wrong_accepts"] += 1
    ordered = sorted(elapsed)
    critical_count = len(rows)
    reviewed_count = sum(row["decision"] == "review" for row in rows)
    accepted_count = critical_count - reviewed_count
    report = {
        "corpus": "gate_b_synthetic_dev_v1",
        "status": "development only; no freeze or independent acceptance claim",
        "transactions_requested": manifest["requested_transactions"],
        "transactions_accepted": manifest["accepted_transactions"],
        "transactions_rejected": manifest["rejected_transactions"],
        "documents": manifest["documents"],
        "pages": manifest["pages"],
        "critical_fields": critical_count,
        "reviewed_fields": reviewed_count,
        "review_rate": reviewed_count / critical_count if critical_count else None,
        "wrong_auto_accepts": wrong_accepts,
        "auto_accepted_fields": accepted_count,
        "silent_error_rate": wrong_accepts / accepted_count if accepted_count else None,
        "false_rejections": false_rejections,
        "false_rejections_by_field": {
            field: counts["false_rejections"] for field, counts in sorted(field_counts.items())
        },
        "review_rate_by_field": {
            field: counts["reviewed"] / counts["fields"]
            for field, counts in sorted(field_counts.items())
            if counts["fields"]
        },
        "wrong_auto_accepts_by_field": dict(sorted(silent_by_field.items())),
        "field_breakdown": {field: dict(counts) for field, counts in sorted(field_counts.items())},
        "review_causes_primary": dict(sorted(cause_counts.items())),
        "review_causes_by_field": {
            field: dict(sorted(counts.items())) for field, counts in sorted(cause_by_field.items())
        },
        "realized_scenarios": scenario_report["scenario_counts_realized"],
        "realized_document_link_counts": scenario_report["link_counts_realized"],
        "date_metadata_counts": scenario_report["supplier_date_metadata_counts"],
        "latency": {
            "initialization_ms": initialization_ms,
            "steady_state_field_mean_ms": sum(elapsed) * 1000 / len(elapsed) if elapsed else None,
            "steady_state_field_p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000
            if ordered
            else None,
            "complete_field_pass_wall_seconds": wall_seconds,
            "includes": "page image loading/cropping, OCR, link context and review decision",
            "note": "lazy model work on the first inference may remain in field timing",
        },
        "ocr_errors": sum(bool(row["model_error"]) for row in rows),
        "ocr_engines": {
            "amount_date_currency": "fine-tuned Arabic PP-OCRv5 mobile; CTC decoder for currency",
            "id": "pretrained Arabic PP-OCRv5 mobile",
            "name": "Surya 2.5",
            "surya_terms": (
                "commercial eligibility unverified; research evaluation only per protocol"
            ),
        },
        "policy_changes": [],
        "labels_used_by_policy": False,
    }
    _write_json(out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--out", type=Path, default=DEV_ROOT)
    generate.add_argument("--fonts", type=Path, default=Path("assets/fonts"))
    generate.add_argument("--ie-dir", type=Path, default=Path("data/pools"))
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--root", type=Path, default=DEV_ROOT)
    evaluate.add_argument(
        "--model-dir", type=Path, default=Path("data/gate_b_full_train_v2/inference")
    )
    evaluate.add_argument("--resume", action="store_true")
    compare = commands.add_parser("compare-partial")
    compare.add_argument("--partial", type=Path, default=PARTIAL_ROOT)
    compare.add_argument("--hashes", type=Path, default=PARTIAL_HASHES)
    compare.add_argument("--completed", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        report = generate_development(args.out, fonts_dir=args.fonts, ie_dir=args.ie_dir)
    elif args.command == "evaluate":
        report = evaluate_development(args.root, model_dir=args.model_dir, resume=args.resume)
    else:
        report = compare_completed_to_partial(args.partial, args.hashes, args.completed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

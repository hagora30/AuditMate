"""Gate B-synthetic development protocol helpers.

Registry construction and preflight operate on G7 training-side pools only.
The policy-facing records contain OCR observations and reference inputs; scoring
helpers that accept expected identities are evaluator-only.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

from auditmate.entity_reference import Registry, name_key
from auditmate.gate_b_reference_policy import TrustedContext, decide
from auditmate.generator.pools import Pools

ARABIC_CONFUSABLE_PAIRS = (
    ("ا", "أ"),
    ("ة", "ه"),
    ("ي", "ى"),
    ("ب", "ت"),
    ("ج", "ح"),
    ("د", "ذ"),
    ("ر", "ز"),
    ("س", "ش"),
    ("ص", "ض"),
    ("ط", "ظ"),
    ("ع", "غ"),
    ("ف", "ق"),
)
ENGLISH_CONFUSABLE_PAIRS = (
    ("O", "Q"),
    ("I", "L"),
    ("E", "F"),
    ("C", "G"),
    ("M", "N"),
    ("B", "P"),
    ("S", "Z"),
)


@dataclass(frozen=True)
class NamePair:
    arabic: str
    english: str
    brand_arabic: str
    brand_english: str

    @property
    def key(self) -> tuple[str, str]:
        return name_key(self.arabic), name_key(self.english)


@dataclass(frozen=True)
class RoleAllocation:
    registry: tuple[NamePair, ...]
    aliases: tuple[tuple[str, str], ...]
    unknown: tuple[NamePair, ...]
    outdated: tuple[tuple[NamePair, NamePair], ...]

    @property
    def all_composed(self) -> tuple[NamePair, ...]:
        return (
            *self.registry,
            *self.unknown,
            *(new for _old, new in self.outdated),
        )


@dataclass(frozen=True)
class CorpusNameAllocation:
    development: RoleAllocation
    final: RoleAllocation


def _brands(pools: Pools, role: str):
    brands = pools.vendor_brands if role == "supplier" else pools.buyer_brands
    return sorted(brands, key=lambda item: (name_key(item.ar), name_key(item.en)))[:20]


def _compositions(pools: Pools, role: str, brand) -> list[NamePair]:
    if role == "supplier":
        pairs = [
            NamePair(
                f"{form.ar} {brand.ar} {sector.ar}",
                f"{brand.en} {sector.en} {form.en_suffix}",
                brand.ar,
                brand.en,
            )
            for form in sorted(pools.legal_forms, key=lambda item: name_key(item.ar))
            for sector in sorted(pools.sectors, key=lambda item: name_key(item.ar))
        ]
    else:
        pairs = [
            NamePair(
                buyer_type.ar.format(b=brand.ar),
                buyer_type.en.format(b=brand.en),
                brand.ar,
                brand.en,
            )
            for buyer_type in sorted(pools.buyer_types, key=lambda item: name_key(item.key))
        ]
    return pairs


def allocate_role_names(pools: Pools, role: str) -> CorpusNameAllocation:
    """Allocate 30 registry, 20 unknown, and 20 outdated-current names per corpus."""
    if pools.split != "dev":
        raise ValueError("Gate B-synthetic names require the G7 train-side dev pool")
    if role not in {"supplier", "customer"}:
        raise ValueError(f"unknown entity role {role!r}")
    brands = _brands(pools, role)
    if len(brands) != 20:
        raise ValueError(f"need 20 distinct {role} brand pairs, found {len(brands)}")

    dev_registry: list[NamePair] = []
    dev_aliases: list[tuple[str, str]] = []
    dev_unknown: list[NamePair] = []
    dev_outdated: list[tuple[NamePair, NamePair]] = []
    final_registry: list[NamePair] = []
    final_aliases: list[tuple[str, str]] = []
    final_unknown: list[NamePair] = []
    final_outdated: list[tuple[NamePair, NamePair]] = []

    for index, brand in enumerate(brands):
        names = _compositions(pools, role, brand)
        if len(names) < 7:
            raise ValueError(f"insufficient {role} compositions for {brand.en!r}")
        if index < 10:
            dev_registry.append(names[0])
            dev_unknown.append(names[1])
            dev_aliases.append((brand.ar, brand.en))
            final_registry.extend(names[2:4])
            final_outdated.extend(zip(names[2:4], names[4:6], strict=True))
            final_unknown.append(names[6])
        else:
            dev_registry.extend(names[0:2])
            dev_outdated.extend(zip(names[0:2], names[2:4], strict=True))
            dev_unknown.append(names[4])
            final_registry.append(names[5])
            final_unknown.append(names[6])
            final_aliases.append((brand.ar, brand.en))

    allocation = CorpusNameAllocation(
        RoleAllocation(
            tuple(dev_registry), tuple(dev_aliases), tuple(dev_unknown), tuple(dev_outdated)
        ),
        RoleAllocation(
            tuple(final_registry), tuple(final_aliases), tuple(final_unknown), tuple(final_outdated)
        ),
    )
    _validate_allocation(allocation, role)
    return allocation


def _validate_allocation(allocation: CorpusNameAllocation, role: str) -> None:
    for corpus_name, corpus in (
        ("development", allocation.development),
        ("final", allocation.final),
    ):
        if (
            len(corpus.registry),
            len(corpus.aliases),
            len(corpus.unknown),
            len(corpus.outdated),
        ) != (
            30,
            10,
            20,
            20,
        ):
            raise ValueError(f"{corpus_name} {role} allocation has incorrect counts")
        composed = [pair.key for pair in corpus.all_composed]
        if len(composed) != len(set(composed)):
            raise ValueError(f"{corpus_name} {role} composed names collide")
        alias_surfaces = [name_key(surface) for alias in corpus.aliases for surface in alias]
        composed_surfaces = [
            name_key(surface)
            for pair in corpus.all_composed
            for surface in (pair.arabic, pair.english)
        ]
        if len(alias_surfaces) != len(set(alias_surfaces)):
            raise ValueError(f"{corpus_name} {role} alias surfaces collide")
        if set(alias_surfaces) & set(composed_surfaces):
            raise ValueError(f"{corpus_name} {role} aliases collide with full-name surfaces")
    dev_names = {pair.key for pair in allocation.development.all_composed}
    final_names = {pair.key for pair in allocation.final.all_composed}
    dev_aliases = {
        name_key(surface) for ar, en in allocation.development.aliases for surface in (ar, en)
    }
    final_aliases = {
        name_key(surface) for ar, en in allocation.final.aliases for surface in (ar, en)
    }
    dev_surfaces = {
        name_key(surface)
        for pair in allocation.development.all_composed
        for surface in (pair.arabic, pair.english)
    }
    final_surfaces = {
        name_key(surface)
        for pair in allocation.final.all_composed
        for surface in (pair.arabic, pair.english)
    }
    if dev_names & final_names or dev_aliases & final_aliases:
        raise ValueError(f"development/final {role} names are not disjoint")
    if (
        dev_surfaces & final_surfaces
        or dev_aliases & final_surfaces
        or final_aliases & dev_surfaces
    ):
        raise ValueError(f"{role} aliases collide with composed names across corpora")


def _replace_once(text: str, old: str, new: str) -> str:
    index = text.find(old)
    if index < 0:
        raise ValueError(f"brand token {old!r} absent from composed name")
    return text[:index] + new + text[index + len(old) :]


def lookalike_candidates(pair: NamePair) -> tuple[tuple[str, str], ...]:
    """Return paired surfaces with one approved single-character edit per script."""
    return tuple(
        (name_key(arabic), name_key(english)) for arabic, english in raw_lookalike_candidates(pair)
    )


def raw_lookalike_candidates(pair: NamePair) -> tuple[tuple[str, str], ...]:
    """Return actual text for the fixed one-code-point-per-script edits."""
    candidates = []
    for ar_index, ar_char in enumerate(pair.brand_arabic):
        for ar_left, ar_right in ARABIC_CONFUSABLE_PAIRS:
            if ar_char not in {ar_left, ar_right}:
                continue
            ar_replacement = ar_right if ar_char == ar_left else ar_left
            ar_brand = (
                pair.brand_arabic[:ar_index] + ar_replacement + pair.brand_arabic[ar_index + 1 :]
            )
            for en_index, en_char in enumerate(pair.brand_english):
                for en_left, en_right in ENGLISH_CONFUSABLE_PAIRS:
                    if en_char not in {en_left, en_right}:
                        continue
                    en_replacement = en_right if en_char == en_left else en_left
                    en_brand = (
                        pair.brand_english[:en_index]
                        + en_replacement
                        + pair.brand_english[en_index + 1 :]
                    )
                    candidate = (
                        _replace_once(pair.arabic, pair.brand_arabic, ar_brand),
                        _replace_once(pair.english, pair.brand_english, en_brand),
                    )
                    candidates.append(candidate)
    return tuple(dict.fromkeys(candidates))


SCENARIO_COUNTS = {
    "canonical_control": 240,
    "approved_alias": 60,
    "outdated_registry_entry": 20,
    "unknown_entity": 20,
    "unapproved_lookalike": 20,
    "document_master_disagreement": 40,
}


def exact_scenario_assignment(seed: int) -> tuple[str, ...]:
    """Deterministically assign the protocol's exact 400-role scenario counts."""
    scenarios = [scenario for scenario, count in SCENARIO_COUNTS.items() for _ in range(count)]
    if len(scenarios) != 400:
        raise ValueError("scenario counts must total 400")
    random.Random(seed).shuffle(scenarios)
    return tuple(scenarios)


def allocation_preflight(pools: Pools) -> dict:
    """Validate exact pool allocation and lookalike capacity without writing data."""
    allocations = {role: allocate_role_names(pools, role) for role in ("supplier", "customer")}
    result = {}
    for role, allocation in allocations.items():
        all_names = set()
        for corpus in (allocation.development, allocation.final):
            all_names.update(
                name_key(surface)
                for pair in corpus.all_composed
                for surface in (pair.arabic, pair.english)
            )
            all_names.update(name_key(surface) for alias in corpus.aliases for surface in alias)
        candidates = {}
        for corpus_name, corpus in (
            ("development", allocation.development),
            ("final", allocation.final),
        ):
            eligible = {
                candidate
                for pair in corpus.registry
                for candidate in lookalike_candidates(pair)
                if candidate[0] not in all_names and candidate[1] not in all_names
            }
            candidates[corpus_name] = eligible
            if len(eligible) < 20:
                raise ValueError(
                    f"{corpus_name} {role} has {len(eligible)} collision-free lookalikes; need 20"
                )
        if candidates["development"] & candidates["final"]:
            raise ValueError(f"development/final {role} lookalikes are not disjoint")
        result[role] = {
            "registry_entities_per_corpus": 30,
            "alias_records_per_corpus": 10,
            "unknown_names_per_corpus": 20,
            "outdated_pairs_per_corpus": 20,
            "composed_names_per_corpus": {
                "development": len(allocation.development.all_composed),
                "final": len(allocation.final.all_composed),
            },
            "collision_free_lookalike_candidates": {
                "development": len(candidates["development"]),
                "final": len(candidates["final"]),
            },
        }
    return result


@dataclass(frozen=True)
class NameObservation:
    """Inference-only OCR observation; deliberately has no label/expected-ID field."""

    field: str
    prediction: str
    confidence: float
    flags: str = ""
    kind: str = "name"

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> NameObservation:
        """Project an OCR result onto the inference-only contract."""
        return cls(
            field=str(values["field"]),
            prediction=str(values["prediction"]),
            confidence=float(values["confidence"]),
            flags=str(values.get("flags", "")),
            kind=str(values.get("kind", "name")),
        )

    def policy_row(self) -> dict[str, object]:
        return {
            "field": self.field,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "flags": self.flags,
            "kind": self.kind,
        }


def name_review_reasons(
    observation: NameObservation,
    evidence: Mapping[str, object],
    registry: Registry,
    context: TrustedContext,
) -> list[str]:
    """Run the name policy using inference-only observation and upstream references."""
    return decide(observation.policy_row(), dict(evidence), registry, context)


def wrong_auto_accept(
    *,
    accepted: bool,
    accepted_value: str | None,
    resolved_entity_id: str | None,
    printed_identity: str,
    expected_entity_id: str,
) -> bool:
    """Evaluator-only outcome; exact print and intended identity must both match."""
    correct = (
        accepted_value is not None
        and name_key(accepted_value) == name_key(printed_identity)
        and resolved_entity_id == expected_entity_id
    )
    return accepted and not correct

"""Independent, versioned entity reference input for conservative Gate B review.

Load only an operator supplied upstream registry. Evaluation labels, OCR output
and transaction truth are never accepted as registry inputs.
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from auditmate.text_norm import date_candidates

DateFormat = Literal["dmy", "mdy", "ymd"]


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Entity(StrictRecord):
    entity_id: str = Field(min_length=1)
    role: Literal["supplier", "customer"]
    canonical_ar: str = Field(min_length=1)
    canonical_en: str = Field(min_length=1)
    approved_aliases: tuple[str, ...] = ()
    date_format: DateFormat | None = None
    provenance: str = Field(min_length=1)


class TransactionReference(StrictRecord):
    reference: str = Field(min_length=1)
    supplier_id: str
    customer_id: str
    provenance: str = Field(min_length=1)


class Registry(StrictRecord):
    version: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    entities: tuple[Entity, ...]
    transactions: tuple[TransactionReference, ...] = ()

    @model_validator(mode="after")
    def validate_links(self):
        ids = {e.entity_id: e for e in self.entities}
        if len(ids) != len(self.entities):
            raise ValueError("duplicate entity ID")
        refs = set()
        for t in self.transactions:
            if t.reference in refs:
                raise ValueError("duplicate transaction reference")
            refs.add(t.reference)
            if (
                t.supplier_id not in ids
                or ids[t.supplier_id].role != "supplier"
                or t.customer_id not in ids
                or ids[t.customer_id].role != "customer"
            ):
                raise ValueError("invalid transaction entity link")
        for e in self.entities:
            if any(not name_key(n) for n in (e.canonical_ar, e.canonical_en, *e.approved_aliases)):
                raise ValueError("empty normalized entity name")
        return self

    def match(self, name: str, role: str, entity_id: str | None = None) -> str | None:
        """Require an exact approved name and an unambiguous identity."""
        key = name_key(name)
        matches = [
            e.entity_id
            for e in self.entities
            if e.role == role
            and key
            and key in {name_key(n) for n in (e.canonical_ar, e.canonical_en, *e.approved_aliases)}
        ]
        if len(matches) != 1 or entity_id is not None and matches[0] != entity_id:
            return None
        return matches[0]

    def resolve_date(self, text: str, supplier_id: str | None) -> date | None:
        candidates = date_candidates(text)
        if len(candidates) == 1:
            return next(iter(candidates))
        supplier = next(
            (e for e in self.entities if e.entity_id == supplier_id and e.role == "supplier"), None
        )
        if not supplier or not supplier.date_format:
            return None
        candidates = date_candidates(text, supplier.date_format)
        return next(iter(candidates)) if len(candidates) == 1 else None

    def transaction(self, reference: str) -> TransactionReference | None:
        return next((t for t in self.transactions if t.reference == reference), None)


class VerifiedLink(StrictRecord):
    """Upstream attestation linking an inference document to known identities."""

    supplier_id: str | None = None
    customer_id: str | None = None
    transaction_reference: str | None = None
    provenance: str = Field(min_length=1)


class LinkManifest(StrictRecord):
    version: str = Field(min_length=1)
    registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    documents: dict[str, VerifiedLink]


def name_key(text: str) -> str:
    # Preserve spelling and order; do not apply Arabic letter folding or fuzzy matching.
    from auditmate.ocr_metrics import normalize_whitespace

    return normalize_whitespace(text).casefold()


def load_registry(path: Path) -> tuple[Registry, str]:
    raw = path.read_bytes()
    return Registry.model_validate_json(raw), hashlib.sha256(raw).hexdigest()

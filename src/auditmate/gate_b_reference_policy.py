"""Conservative reference checks for the diagnostic hybrid review policy.

Context must come from a separately verified upstream link, never a label or
an OCR-derived guess. Missing context cannot establish a date convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from auditmate.entity_reference import Registry
from auditmate.gate_b_business_review import currency_value
from auditmate.gate_b_hybrid_review import id_valid
from auditmate.gate_b_review import amount_value
from auditmate.text_norm import date_candidates


@dataclass(frozen=True)
class TrustedContext:
    """Independently verified IDs supplied by the calling application."""

    supplier_id: str | None = None
    customer_id: str | None = None
    transaction_reference: str | None = None


def decide(
    row: dict,
    evidence: dict,
    registry: Registry | None = None,
    context: TrustedContext | None = None,
) -> list[str]:
    """Return review reasons using predictions and evidence only.

    The caller supplies the existing fixed flags and confidence. A registry
    match never overrides a failed format, confidence or consistency check.
    """
    kind, pred = row["kind"], row["prediction"]
    flags = [f for f in row.get("flags", "").split("|") if f and f != "low_or_invalid_confidence"]
    score = row["confidence"]
    threshold = {"name": 0.0, "date": 0.95, "id": 0.8, "currency": 0.0, "amount": 0.9}.get(kind)
    if threshold is None:
        flags.append("unknown_kind")
    elif not math.isfinite(score) or not threshold <= score <= 1:
        flags.append("low_or_invalid_confidence")
    if not pred.strip():
        flags.append("empty")
    ctx = context or TrustedContext()
    if not registry and any((ctx.supplier_id, ctx.customer_id, ctx.transaction_reference)):
        flags.append("reference_unavailable")
    if ctx.transaction_reference and registry:
        ref = registry.transaction(ctx.transaction_reference)
        if (
            not ref
            or (ctx.supplier_id and ref.supplier_id != ctx.supplier_id)
            or (ctx.customer_id and ref.customer_id != ctx.customer_id)
        ):
            flags.append("reference_conflict")
        elif ref:
            ctx = TrustedContext(ref.supplier_id, ref.customer_id, ref.reference)
    if registry:
        for role, entity_id in (("supplier", ctx.supplier_id), ("customer", ctx.customer_id)):
            if entity_id and not any(
                e.entity_id == entity_id and e.role == role for e in registry.entities
            ):
                flags.append("unknown_or_conflicting_entity_id")
    if kind == "name":
        # Existing project fields identify the role; unknown roles need review.
        field = row["field"]
        role = {
            "vendor_name": "supplier",
            "supplier_name": "supplier",
            "buyer_name": "customer",
            "customer_name": "customer",
        }.get(field)
        expected = ctx.supplier_id if role == "supplier" else ctx.customer_id
        match = registry.match(pred, role, expected) if registry and role else None
        if expected and not match:
            flags.append("name_identity_conflict_or_missing")
        elif registry and not match:
            flags.append("unknown_or_ambiguous_name")
        elif not match and (not evidence.get("name_support") or evidence.get("name_conflict")):
            flags.append("name_no_strict_support")
    elif kind == "date":
        candidates = date_candidates(pred)
        if len(candidates) != 1:
            resolved = (
                registry.resolve_date(pred, ctx.supplier_id)
                if registry and ctx.supplier_id
                else None
            )
            if resolved is None:
                flags.append("invalid_or_ambiguous_date")
            else:
                flags = [f for f in flags if f != "invalid_date"]
    elif kind == "id" and not id_valid(row["field"], pred):
        flags.append("id_format")
    elif kind == "currency" and currency_value(pred) is None:
        flags.append("unknown_or_ambiguous_currency")
    elif kind == "amount" and amount_value(pred) is None:
        flags.append("invalid_amount")
    return sorted(set(flags))

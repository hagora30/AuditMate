from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from auditmate.devlcodes_adapter import Projection, project_documents

DATE_KEYS = {
    "purchase_order": "order_date",
    "invoice": "invoice_date",
    "duplicate_invoice": "invoice_date",
    "warehouse_receipt": "received_date",
}


@dataclass(frozen=True)
class ProjectionV2:
    documents: tuple
    review_reasons: tuple[str, ...]
    unmapped_observations: tuple[str, ...]
    assumptions: tuple[str, ...]
    date_formats_used: tuple[str, ...]


def parse_source_date(value: Any) -> tuple[str | None, str | None, bool]:
    """Return ISO date, source format label, and slash-order conflict status."""
    if not isinstance(value, str) or not value.strip():
        return None, None, False
    text = value.strip()
    for fmt, label in (
        ("%b %d, %Y", "mon-dd-yyyy"),
        ("%B %d, %Y", "month-dd-yyyy"),
        ("%d-%b-%Y", "dd-mon-yyyy"),
        ("%Y-%m-%d", "iso-yyyy-mm-dd"),
    ):
        try:
            return datetime.strptime(text, fmt).date().isoformat(), label, False
        except ValueError:
            continue
    match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if not match:
        return None, None, False
    first, second = int(match.group(1)), int(match.group(2))
    if first > 12 and second <= 12:
        return None, "slash-dmy-conflict", True
    if first > 12 or second > 12:
        try:
            return datetime.strptime(text, "%m/%d/%Y").date().isoformat(), "slash-mdy", False
        except ValueError:
            return None, "slash-invalid", False
    # Both components are <=12. Role-level training evidence supports MDY; no DMY
    # examples were observed. The choice remains visible in date_formats_used.
    try:
        return (
            datetime.strptime(text, "%m/%d/%Y").date().isoformat(),
            "slash-mdy-ambiguous-resolved-by-source",
            False,
        )
    except ValueError:
        return None, "slash-invalid", False


def _payload(value: str | Mapping[str, Any]) -> dict[str, Any]:
    return (
        json.loads(value, parse_float=Decimal)
        if isinstance(value, str)
        else json.loads(json.dumps(value, default=str), parse_float=Decimal)
    )


def project_documents_v2(
    document_payload: str | Mapping[str, Any], *, case_id: str = "case", assume_usd: bool = False
) -> ProjectionV2:
    """Project observed documents; only an explicit flag can supply assumed USD."""
    raw = _payload(document_payload)
    reasons: list[str] = []
    observations: list[str] = []
    assumptions: list[str] = []
    used: Counter[str] = Counter()
    for role, date_key in DATE_KEYS.items():
        doc = raw.get(role)
        if not isinstance(doc, dict):
            continue
        original = doc.get(date_key)
        parsed, format_name, conflict = parse_source_date(original)
        if parsed is not None:
            doc[date_key] = parsed
            used[format_name or "unknown"] += 1
        else:
            reason = (
                "unparseable_date"
                if original is not None and str(original).strip()
                else "missing_date"
            )
            reasons.append(f"{reason}:{role}")
            observations.append(f"{role}.{date_key}")
        if conflict:
            reasons.append(f"conflicting_slash_date_order:{role}")
            observations.append(f"{role}.{date_key}")

    if assume_usd:
        for role in ("purchase_order", "invoice", "duplicate_invoice"):
            doc = raw.get(role)
            if isinstance(doc, dict) and not doc.get("currency"):
                doc["currency"] = "USD"
        assumptions.append("assume USD for this synthetic dataset; not inferred from dollar signs")

    projected: Projection = project_documents(raw, case_id=case_id)
    retained = tuple(
        reason
        for reason in projected.review_reasons
        if not reason.startswith("missing_or_unparseable_date:")
    )
    all_reasons = tuple(dict.fromkeys((*retained, *reasons)))
    all_observations = tuple(dict.fromkeys((*projected.unmapped_observations, *observations)))
    return ProjectionV2(
        projected.documents,
        all_reasons,
        all_observations,
        tuple(assumptions),
        tuple(name for name, count in sorted(used.items()) for _ in range(count)),
    )


def project_record_v2(record: Mapping[str, Any], *, assume_usd: bool = False) -> ProjectionV2:
    """Read only case ID and structured document payload, never labels or verdicts."""
    if "ground_truth_json" not in record:
        raise ValueError("record has no structured document payload")
    return project_documents_v2(
        record["ground_truth_json"],
        case_id=str(record.get("case_id", "case")),
        assume_usd=assume_usd,
    )

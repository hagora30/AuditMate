import pytest
from pydantic import ValidationError

from auditmate.entity_reference import LinkManifest, Registry, load_registry
from auditmate.gate_b_reference_policy import TrustedContext, decide


@pytest.fixture
def registry():
    # Handwritten test fixtures, never derived from evaluation labels.
    return Registry.model_validate(
        {
            "version": "test-1",
            "provenance": "unit fixture",
            "entities": [
                {
                    "entity_id": "S1",
                    "role": "supplier",
                    "canonical_ar": "شركة النور",
                    "canonical_en": "Al Noor",
                    "approved_aliases": ["Noor Ltd"],
                    "date_format": "dmy",
                    "provenance": "fixture",
                },
                {
                    "entity_id": "C1",
                    "role": "customer",
                    "canonical_ar": "شركة الأمل",
                    "canonical_en": "Al Amal",
                    "provenance": "fixture",
                },
            ],
            "transactions": [
                {
                    "reference": "T1",
                    "supplier_id": "S1",
                    "customer_id": "C1",
                    "provenance": "fixture",
                }
            ],
        }
    )


def row(kind, prediction, field="vendor_name"):
    return {"kind": kind, "prediction": prediction, "field": field, "confidence": 0.99, "flags": ""}


def test_exact_alias_and_lookalike(registry):
    for name in ("شركة النور", "Al Noor", "Noor Ltd"):
        assert not decide(row("name", name), {}, registry, TrustedContext(supplier_id="S1"))
    assert decide(row("name", "Al Noer"), {}, registry)
    assert decide(row("name", "Al Noor"), {}, registry, TrustedContext(supplier_id="C1"))
    assert decide(row("name", "Al Noor"), {}, registry, TrustedContext(supplier_id="missing"))


def test_date_requires_trusted_link(registry):
    r = row("date", "03/04/2026")
    assert decide(r, {}, registry)
    assert not decide(r, {}, registry, TrustedContext(supplier_id="S1"))
    assert not decide(r, {}, registry, TrustedContext(transaction_reference="T1"))
    assert decide(r, {}, registry, TrustedContext(supplier_id="wrong", transaction_reference="T1"))
    assert decide(row("date", "31/02/2026"), {}, registry, TrustedContext(supplier_id="S1"))


def test_missing_reference_and_conflicts(registry):
    assert decide(row("name", "Unknown"), {}, registry)
    assert decide(row("name", "Al Noor"), {"name_support": False})
    assert not decide(row("name", "Al Noor"), {"name_support": True})
    assert decide(row("name", "Al Noor"), {"name_support": True, "name_conflict": True})
    assert decide(
        row("name", "Al Noor"), {}, registry, TrustedContext(transaction_reference="missing")
    )


def test_id_and_currency_safeguards():
    assert decide(row("id", "INV-123", "invoice_number"), {})
    assert not decide(row("id", "INV-2026-12345", "invoice_number"), {})
    assert decide(row("currency", "$"), {})


def test_invalid_registry_and_hash(registry, tmp_path):
    data = registry.model_dump(mode="json")
    data["entities"].append(data["entities"][0])
    with pytest.raises(ValidationError):
        Registry.model_validate(data)
    path = tmp_path / "registry.json"
    path.write_text(registry.model_dump_json(), encoding="utf-8")
    loaded, digest = load_registry(path)
    assert loaded == registry and len(digest) == 64


def test_link_manifest_and_date_with_existing_flag(registry):
    links = LinkManifest.model_validate(
        {
            "version": "fixture",
            "registry_sha256": "a" * 64,
            "documents": {"doc": {"supplier_id": "S1", "provenance": "upstream fixture"}},
        }
    )
    r = row("date", "03/04/2026")
    r["flags"] = "invalid_date"
    assert not decide(r, {}, registry, TrustedContext(links.documents["doc"].supplier_id))
    with pytest.raises(ValidationError):
        LinkManifest.model_validate(
            {"version": "fixture", "registry_sha256": "bad", "documents": {}}
        )

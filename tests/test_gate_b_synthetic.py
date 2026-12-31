import hashlib
import json
import os
import subprocess
import sys
from datetime import date

from auditmate.entity_reference import Registry
from auditmate.gate_b_reference_policy import TrustedContext, decide
from auditmate.gate_b_synthetic import (
    NameObservation,
    allocation_preflight,
    name_review_reasons,
    wrong_auto_accept,
)
from auditmate.gate_b_synthetic_generator import (
    _check_storage_headroom,
    apply_supplier_date_format,
    compare_completed_to_partial,
)
from auditmate.generator.dataset import assign_document_templates
from auditmate.generator.html_render import build_document_html
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.text_norm import date_candidates


def synthetic_registry():
    return Registry.model_validate(
        {
            "version": "test-v1",
            "provenance": "unit-test fixture",
            "entities": [
                {
                    "entity_id": "S1",
                    "role": "supplier",
                    "canonical_ar": "شركة النور",
                    "canonical_en": "Al Noor",
                    "provenance": "fixture",
                },
                {
                    "entity_id": "S2",
                    "role": "supplier",
                    "canonical_ar": "شركة الأمل",
                    "canonical_en": "Al Amal",
                    "provenance": "fixture",
                },
                {
                    "entity_id": "C1",
                    "role": "customer",
                    "canonical_ar": "شركة السلام",
                    "canonical_en": "El Salam",
                    "provenance": "fixture",
                },
            ],
        }
    )


def test_pool_preflight_matches_fixed_capacity_and_disjoint_lookalikes():
    result = allocation_preflight(load_pools("dev"))
    assert result["supplier"]["composed_names_per_corpus"] == {
        "development": 70,
        "final": 70,
    }
    assert result["customer"]["composed_names_per_corpus"] == {
        "development": 70,
        "final": 70,
    }
    assert result["supplier"]["collision_free_lookalike_candidates"] == {
        "development": 102,
        "final": 75,
    }
    assert result["customer"]["collision_free_lookalike_candidates"] == {
        "development": 175,
        "final": 167,
    }


def test_label_changes_or_removal_do_not_change_policy_input_or_output():
    registry = synthetic_registry()
    base = {
        "kind": "name",
        "field": "vendor_name",
        "prediction": "Al Noor",
        "confidence": 0.99,
        "flags": "",
    }
    with_label = {**base, "label": "Al Noor", "expected_entity_id": "S1"}
    changed_label = {**base, "label": "Another Supplier", "expected_entity_id": "S2"}
    no_label = dict(base)
    observations = [
        NameObservation.from_mapping(record) for record in (with_label, changed_label, no_label)
    ]
    assert observations[0].policy_row() == observations[1].policy_row()
    assert observations[1].policy_row() == observations[2].policy_row()
    assert "label" not in observations[0].policy_row()
    results = [
        name_review_reasons(item, {}, registry, TrustedContext(supplier_id="S1"))
        for item in observations
    ]
    assert results[0] == results[1] == results[2] == []


def test_unapproved_lookalike_and_unknown_supplier_go_to_review():
    registry = synthetic_registry()
    for prediction in ("Al Norr", "Unlisted Supplier Co"):
        observation = NameObservation("vendor_name", prediction, 0.99)
        reasons = name_review_reasons(observation, {}, registry, TrustedContext(supplier_id="S1"))
        assert reasons


def test_ambiguous_date_without_supplier_format_metadata_goes_to_review():
    registry = synthetic_registry()
    row = {
        "kind": "date",
        "field": "invoice_date",
        "prediction": "03/04/2026",
        "confidence": 0.99,
        "flags": "",
    }
    reasons = decide(
        row,
        {},
        registry,
        TrustedContext(supplier_id="S1"),
    )
    assert "invalid_or_ambiguous_date" in reasons


def test_gate_b_supplier_date_override_renders_all_numeric_conventions():
    pools = load_pools("dev")
    sampled = sample_transaction(0, SamplerConfig(master_seed=20261229), pools)
    templates = assign_document_templates(sampled, 20261230)
    for doc_id, content in sampled.documents.items():
        base = content.model_copy(update={"date_format": "dmy"})
        plan = build_document_html(base, templates[doc_id], "file:///fonts", 20261230)
        for convention in ("dmy", "mdy", "ymd"):
            formatted = apply_supplier_date_format(plan, convention, 20261230)
            assert formatted.style.date_format == convention
            for field in {
                "po_date",
                "invoice_date",
                "due_date",
                "delivery_date",
                "requested_delivery_date",
            }:
                if field in formatted.fields:
                    expected = date.fromisoformat(formatted.fields[field].value)
                    assert date_candidates(formatted.fields[field].surface, convention) == {
                        expected
                    }


def test_supplier_date_surfaces_are_independent_of_python_hash_seed():
    script = """
import hashlib
from pathlib import Path
from auditmate.gate_b_synthetic_generator import apply_supplier_date_format
from auditmate.generator.dataset import assign_document_templates
from auditmate.generator.html_render import build_document_html
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction

sample = sample_transaction(1, SamplerConfig(master_seed=20261229), load_pools("dev"))
templates = assign_document_templates(sample, 20261230)
for doc, content in sample.documents.items():
    content = content.model_copy(update={"date_format": "dmy"})
    plan = build_document_html(content, templates[doc], "file:///fonts", 20261230)
    plan = apply_supplier_date_format(plan, "mdy", 20261230)
    print(doc, hashlib.sha256(plan.html.encode()).hexdigest())
"""
    outputs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        outputs.append(subprocess.check_output([sys.executable, "-c", script], env=env))
    assert outputs[0] == outputs[1]


def test_wrong_but_consistent_supplier_link_acceptance_is_scored_as_silent_error():
    registry = synthetic_registry()
    observation = NameObservation("vendor_name", "Al Amal", 0.99)
    # The upstream link is internally consistent with S2, but evaluator-only truth
    # says this document should identify S1. The policy cannot detect that lie alone.
    reasons = name_review_reasons(observation, {}, registry, TrustedContext(supplier_id="S2"))
    assert reasons == []
    assert wrong_auto_accept(
        accepted=True,
        accepted_value="Al Amal",
        resolved_entity_id="S2",
        printed_identity="Al Amal",
        expected_entity_id="S1",
    )


def test_storage_preflight_requires_fifty_percent_headroom():
    passed = _check_storage_headroom({"D:": 100}, {"D:": 150})
    assert passed["D:"]["passes"]
    try:
        _check_storage_headroom({"D:": 100}, {"D:": 149})
    except OSError as error:
        assert "50% storage headroom" in str(error)
    else:
        raise AssertionError("storage preflight accepted less than 50% headroom")


def test_partial_comparison_excludes_failed_transaction_and_detects_mismatch(tmp_path):
    partial = tmp_path / "partial"
    rebuilt = tmp_path / "rebuilt"
    partial.mkdir()
    rebuilt.mkdir()
    (partial / "registry.json").write_text("same", encoding="utf-8")
    (partial / "dlv_d000024a.json").write_text("old failed data", encoding="utf-8")
    (rebuilt / "registry.json").write_text("same", encoding="utf-8")
    (rebuilt / "dlv_d000024a.json").write_text("new failed data", encoding="utf-8")
    payload = {
        "file_count": 2,
        "total_bytes": 20,
        "files": [
            {
                "path": "registry.json",
                "bytes": 4,
                "sha256": hashlib.sha256(b"same").hexdigest(),
            },
            {
                "path": "dlv_d000024a.json",
                "bytes": len(b"old failed data"),
                "sha256": hashlib.sha256(b"old failed data").hexdigest(),
            },
        ],
    }
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps(payload), encoding="utf-8")
    report = compare_completed_to_partial(partial, hashes, rebuilt)
    assert report["passed"]
    assert report["files_compared"] == 1
    (rebuilt / "registry.json").write_text("changed", encoding="utf-8")
    report = compare_completed_to_partial(partial, hashes, rebuilt)
    assert not report["passed"]
    assert report["mismatches"][0]["path"] == "registry.json"

from __future__ import annotations

import pytest

from auditmate.generator.dataset import AcceptedTransaction, build_transaction
from auditmate.generator.degradation import choose_document_level
from auditmate.generator.degrade_spec import DegradationConfig
from auditmate.generator.discrepancy_injection import (
    DISCREPANCY_TYPES,
    InjectionError,
    inject_discrepancy,
)
from auditmate.generator.pools import load_pools
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.transaction_validator import validate_transaction


@pytest.fixture(scope="module")
def clean_samples():
    pools = load_pools("dev")
    return [
        sample_transaction(i, SamplerConfig(master_seed=301), pools)
        for i in range(40)
        if sample_transaction(i, SamplerConfig(master_seed=301), pools).scenario == "clean"
    ]


@pytest.mark.parametrize("discrepancy_type", DISCREPANCY_TYPES)
def test_each_taxonomy_type_injects_a_valid_record(clean_samples, discrepancy_type):
    failures = []
    for sampled in clean_samples:
        try:
            injected = inject_discrepancy(sampled, discrepancy_type)
        except InjectionError as error:
            failures.append(str(error))
            continue
        assert len(injected.transaction.discrepancies) == 1
        discrepancy = injected.transaction.discrepancies[0]
        assert discrepancy.type == discrepancy_type
        assert discrepancy.true_value != discrepancy.document_value
        assert validate_transaction(injected.transaction) == []
        return
    pytest.fail(f"no clean sample supported {discrepancy_type}: {failures}")


def test_injection_is_deterministic_and_does_not_mutate_sampler_output(clean_samples):
    sampled = clean_samples[0]
    original = sampled.transaction.model_dump(mode="json")
    first = inject_discrepancy(sampled, "price_differs_from_po")
    second = inject_discrepancy(sampled, "price_differs_from_po")
    assert first.transaction.model_dump(mode="json") == second.transaction.model_dump(mode="json")
    assert first.documents == second.documents
    assert sampled.transaction.model_dump(mode="json") == original


def test_unknown_discrepancy_type_is_rejected(clean_samples):
    with pytest.raises(ValueError, match="unknown discrepancy"):
        inject_discrepancy(clean_samples[0], "not_a_type")


@pytest.mark.parametrize("discrepancy_type", DISCREPANCY_TYPES)
def test_discrepancy_survives_render_annotation_and_transaction_gates(
    clean_samples, discrepancy_type, tmp_path, make_renderer, fonts_dir
):
    injected = next(
        inject_discrepancy(sampled, discrepancy_type)
        for sampled in clean_samples
        if _can_inject(sampled, discrepancy_type)
    )
    config = DegradationConfig(
        level_weights={"clean": 1.0, "mild": 0.0, "moderate": 0.0, "severe": 0.0}
    )
    levels = {
        ref.doc_id: choose_document_level(config, 301, ref.doc_id)
        for ref in injected.transaction.documents
    }
    result = build_transaction(
        injected,
        renderer=make_renderer(),
        out_dir=tmp_path / discrepancy_type,
        fonts_uri=fonts_dir.as_uri(),
        master_seed=301,
        degradation_config=config,
        degradation_levels=levels,
    )
    assert isinstance(result, AcceptedTransaction), (result.gate, result.reasons)


def _can_inject(sampled, discrepancy_type):
    try:
        inject_discrepancy(sampled, discrepancy_type)
    except InjectionError:
        return False
    return True

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from auditmate.annotation import Annotation
from auditmate.generator import dataset
from auditmate.generator.annotation_builder import AnnotationBuildError
from auditmate.generator.dataset import (
    assign_document_templates,
    build_dataset,
    check_separation,
    font_hashes,
    remove_transaction_files,
    subset_for,
    templates_digest,
)
from auditmate.generator.degradation import choose_document_level
from auditmate.generator.degrade_spec import DegradationConfig
from auditmate.generator.html_render import build_document_html
from auditmate.generator.render import RenderError
from auditmate.generator.sampler import SamplerConfig, sample_transaction
from auditmate.generator.templates import get_template, templates_for
from auditmate.transaction import Discrepancy, Transaction
from auditmate.transaction_validator import validate_transaction
from auditmate.validator import Issue, validate_annotation

SEED = 7


def run(tmp_path, make_pools, make_renderer, fonts_dir, *, split="dev", count=8, seed=SEED, **kw):
    renderer = kw.pop("renderer", None) or make_renderer()
    out = kw.pop("out", tmp_path / "out")
    degradation_config = kw.pop(
        "degradation_config",
        DegradationConfig(
            level_weights={"clean": 1.0, "mild": 0.0, "moderate": 0.0, "severe": 0.0}
        ),
    )
    report = build_dataset(
        SamplerConfig(master_seed=seed),
        make_pools(split, kw.pop("tag", "a")),
        renderer=renderer,
        out_dir=out,
        fonts_dir=fonts_dir,
        browser_version="fake-1",
        count=count,
        degradation_config=degradation_config,
        **kw,
    )
    return report, out, renderer


def files_of(out: Path, *doc_ids: str) -> list[Path]:
    return [p for p in out.rglob("*") if p.is_file() and any(d in p.name for d in doc_ids)]


def doc_ids_of(report_txn, out: Path) -> list[str]:
    return [e.doc_id for e in report_txn.entries]


def test_the_held_out_split_is_always_test_unseen():
    assert {subset_for(f"txn_h{i}", "heldout", SEED) for i in range(50)} == {"test_unseen"}


def test_dataset_rejects_sampler_discrepancies_before_the_injection_stage(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    pools = make_pools()
    config = SamplerConfig(master_seed=SEED)
    sampled = dataset.sample_transaction(0, config, pools)
    invoice = next(ref for ref in sampled.transaction.documents if ref.doc_type == "invoice")
    discrepancy = Discrepancy(
        id="d1",
        type="price_differs_from_po",
        document=invoice.doc_id,
        location="fields.total",
        true_value="10.00",
        document_value="11.00",
    )
    invalid = replace(
        sampled,
        transaction=sampled.transaction.model_copy(update={"discrepancies": [discrepancy]}),
    )
    monkeypatch.setattr(dataset, "sample_transaction", lambda *args, **kwargs: invalid)

    with pytest.raises(ValueError, match="sampler output failed content checks: DISCREPANCY"):
        build_dataset(
            config,
            pools,
            renderer=make_renderer(),
            out_dir=tmp_path / "out",
            fonts_dir=fonts_dir,
            browser_version="fake-1",
            count=1,
            discrepancy_share=0.0,
        )


def test_dev_subsets_follow_an_80_10_10_split_by_transaction_hash():
    counts = {"train": 0, "validation": 0, "test_seen": 0}
    for i in range(5000):
        counts[subset_for(f"txn_d{i:06d}", "dev", SEED)] += 1
    assert 0.77 < counts["train"] / 5000 < 0.83
    assert 0.08 < counts["validation"] / 5000 < 0.12
    assert 0.08 < counts["test_seen"] / 5000 < 0.12


def test_the_subset_is_deterministic_and_depends_on_the_seed():
    ids = [f"txn_d{i:06d}" for i in range(200)]
    assert [subset_for(i, "dev", 1) for i in ids] == [subset_for(i, "dev", 1) for i in ids]
    assert [subset_for(i, "dev", 1) for i in ids] != [subset_for(i, "dev", 2) for i in ids]


def test_an_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="unknown split"):
        subset_for("txn_x", "other", SEED)


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_the_po_uses_the_buyer_template_and_the_other_documents_the_vendor_template(
    split, make_pools
):
    for index in range(20):
        sampled = sample_transaction(index, SamplerConfig(master_seed=SEED), make_pools(split))
        templates = assign_document_templates(sampled, SEED)
        by_type = {r.doc_id: r.doc_type for r in sampled.transaction.documents}
        non_po = {templates[d].template_id for d, t in by_type.items() if t != "purchase_order"}
        assert len(non_po) == 1
        allowed = {t.template_id for t in templates_for(split)}
        assert {t.template_id for t in templates.values()} <= allowed
        assert templates == assign_document_templates(sampled, SEED)


def test_template_assignment_varies_across_transactions_and_seeds(make_pools):
    config = SamplerConfig(master_seed=SEED)
    seen = {
        tuple(
            sorted(
                t.template_id
                for t in assign_document_templates(
                    sample_transaction(i, config, make_pools()), SEED
                ).values()
            )
        )
        for i in range(30)
    }
    assert len(seen) > 3


def test_every_transaction_is_accepted_and_every_file_is_written(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir)
    assert report.rejected == () and len(report.accepted) == 8
    assert report.separation_issues == ()
    for transaction in report.accepted:
        assert (out / "transactions" / f"{transaction.transaction_id}.json").exists()
        for entry in transaction.entries:
            assert (out / "annotations" / f"{entry.doc_id}.json").exists()
            assert (out / "html" / f"{entry.doc_id}.html").exists()
            assert (out / "pdf" / f"{entry.doc_id}.pdf").exists()
            assert list((out / "images").glob(f"{entry.doc_id}_p*.png"))
            assert (out / "degradation" / f"{entry.doc_id}.json").exists()


def test_the_stored_files_load_and_pass_the_validators_again(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir)
    for transaction in report.accepted:
        txn = Transaction.model_validate_json(
            (out / "transactions" / f"{transaction.transaction_id}.json").read_text(
                encoding="utf-8"
            )
        )
        annotations = {}
        for entry in transaction.entries:
            text = (out / "annotations" / f"{entry.doc_id}.json").read_text(encoding="utf-8")
            annotation = Annotation.model_validate_json(text)
            assert validate_annotation(annotation) == []
            assert all((out / page.image).exists() for page in annotation.pages)
            annotations[entry.doc_id] = annotation
        assert validate_transaction(txn, annotations) == []


def test_arabic_text_is_stored_as_utf8_not_escaped(tmp_path, make_pools, make_renderer, fonts_dir):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=2)
    text = (out / "annotations" / f"{report.accepted[0].entries[0].doc_id}.json").read_text(
        encoding="utf-8"
    )
    assert any("\u0600" <= c <= "\u06ff" for c in text)
    assert "\\u06" not in text


def test_a_run_is_reproducible_and_the_seed_matters(tmp_path, make_pools, make_renderer, fonts_dir):
    _, a, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, out=tmp_path / "a")
    _, b, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, out=tmp_path / "b")
    _, c, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, out=tmp_path / "c", seed=SEED + 1)

    def snapshot(root: Path):
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
            and p.parent.name in {"annotations", "transactions", "degradation"}
            or p.name == "splits.json"
        }

    assert snapshot(a) == snapshot(b)
    assert snapshot(a) != snapshot(c)


def test_annotation_meta_matches_the_split_entry(tmp_path, make_pools, make_renderer, fonts_dir):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir)
    splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))["documents"]
    for transaction in report.accepted:
        for entry in transaction.entries:
            meta = json.loads(
                (out / "annotations" / f"{entry.doc_id}.json").read_text(encoding="utf-8")
            )["meta"]
            assert splits[entry.doc_id] == {
                "split": transaction.subset,
                "transaction_id": transaction.transaction_id,
                "template_id": meta["template_id"],
                "font_id": meta["font_id"],
                "name_pool_id": "pool_dev",
                "degradation_level": meta["degradation_level"],
            }


def test_all_documents_of_a_transaction_share_one_subset(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=30)
    for transaction in report.accepted:
        assert {e.subset for e in transaction.entries} == {transaction.subset}
        assert transaction.subset in {"train", "validation", "test_seen"}


def test_the_held_out_split_uses_only_held_out_templates_and_goes_to_test_unseen(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, split="heldout", count=15)
    assert {t.subset for t in report.accepted} == {"test_unseen"}
    ids = {e.template_id for t in report.accepted for e in t.entries}
    assert ids <= {"T5", "T6", "T8"}


def test_the_dev_split_never_uses_held_out_templates_or_fonts(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=40)
    entries = [e for t in report.accepted for e in t.entries]
    assert not {e.template_id for e in entries} & {"T5", "T6", "T8"}
    assert "Cairo" not in {e.font_id for e in entries}


def test_the_manifest_records_what_is_needed_to_reproduce_the_run(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=6, start_index=3)
    run_record = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["runs"]["dev"]
    assert run_record["config"]["master_seed"] == SEED
    assert run_record["browser_version"] == "fake-1"
    assert run_record["templates_digest"] == templates_digest()
    assert run_record["pools_digest"] == dataset.pools_digest(make_pools("dev"))
    assert run_record["pools_version"] == "toy-a"
    assert set(run_record["font_hashes"]) == {"Amiri/Amiri-Regular.ttf", "Amiri/Amiri-Bold.ttf"}
    assert (run_record["start_index"], run_record["requested"], run_record["accepted"]) == (3, 6, 6)
    assert run_record["rejected"] == []
    assert sum(run_record["subsets"].values()) == 6
    assert set(run_record["subsets"]) == {"train", "validation", "test_seen"}
    degradation = run_record["degradation"]
    assert degradation["config_digest"]
    assert degradation["versions"]["pillow"] and degradation["versions"]["numpy"]
    assert set(degradation["sidecars"]) == {
        entry.doc_id for transaction in report.accepted for entry in transaction.entries
    }
    assert degradation["stats"]["transaction_rejection_rate"] == 0
    for doc_id, link in degradation["sidecars"].items():
        assert link["path"] == f"degradation/{doc_id}.json"
        assert (out / link["path"]).exists()
        assert len(link["sha256"]) == 64
    assert report.accepted[0].transaction_id == "txn_d000003"


def test_levels_are_assigned_per_document_and_saved_in_annotations_and_sidecars(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    config = DegradationConfig()
    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=4,
        degradation_config=config,
    )
    for transaction in report.accepted:
        for entry in transaction.entries:
            expected = choose_document_level(config, SEED, entry.doc_id)
            annotation = json.loads(
                (out / "annotations" / f"{entry.doc_id}.json").read_text(encoding="utf-8")
            )
            sidecar = json.loads(
                (out / "degradation" / f"{entry.doc_id}.json").read_text(encoding="utf-8")
            )
            assert annotation["meta"]["degradation_level"] == expected
            assert sidecar["level"] == expected
            assert sidecar["master_seed"] == SEED


def test_a_moderate_dataset_build_degrades_rasters_but_keeps_clean_pdfs(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    renderer = make_renderer()
    render = renderer.render
    clean_hashes = {}

    def remember_clean(plan, out_dir):
        result = render(plan, out_dir)
        clean_hashes[plan.doc_id] = [path.read_bytes() for path in result.image_paths]
        return result

    renderer.render = remember_clean
    moderate_only = DegradationConfig(
        level_weights={"clean": 0.0, "mild": 0.0, "moderate": 1.0, "severe": 0.0}
    )
    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=1,
        renderer=renderer,
        degradation_config=moderate_only,
    )

    assert report.rejected == ()
    for entry in report.accepted[0].entries:
        sidecar = json.loads(
            (out / "degradation" / f"{entry.doc_id}.json").read_text(encoding="utf-8")
        )
        assert sidecar["level"] == "moderate"
        assert sidecar["metrics"]["c_box_min"] >= 0.98
        assert (out / "pdf" / f"{entry.doc_id}.pdf").read_bytes() == b"%PDF-1.7"
        scanned = (out / "images" / f"{entry.doc_id}_p0.png").read_bytes()
        assert scanned != clean_hashes[entry.doc_id][0]


def test_a_degradation_gate_failure_rejects_the_transaction_and_cleans_sidecars(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    renderer = make_renderer()
    render = renderer.render

    def blank_text(plan, out_dir):
        result = render(plan, out_dir)
        from PIL import Image

        for path in result.image_paths:
            size = result.geometry.pages[0]
            Image.new("RGB", (size.width, size.height), "white").save(path, format="PNG")
        return result

    renderer.render = blank_text
    clean_only = DegradationConfig(
        level_weights={"clean": 1.0, "mild": 0.0, "moderate": 0.0, "severe": 0.0}
    )
    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=1,
        renderer=renderer,
        degradation_config=clean_only,
    )

    assert len(report.rejected) == 1
    assert report.rejected[0].gate == "degradation"
    assert "original text-ink mask is empty" in report.rejected[0].reasons[0]
    assert not list((out / "degradation").glob("*.json"))
    stats = report.degradation_summary["by_level"]["clean"]
    assert stats["transactions_assigned"] == 1
    assert stats["transactions_rejected"] == 1
    assert stats["transaction_rejection_rate"] == 1
    assert stats["documents_assigned"] == stats["documents_rejected"] >= 3
    assert stats["documents_accepted"] == 0
    assert stats["pages_attempted_in_rejected_transactions"] == 1


def test_the_dev_and_held_out_runs_share_one_dataset_without_overwriting_each_other(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    dev, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=10)
    held, _, _ = run(
        tmp_path, make_pools, make_renderer, fonts_dir, split="heldout", count=5, tag="b"
    )
    assert held.separation_issues == ()
    splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))["documents"]
    assert {v["split"] for v in splits.values()} >= {"test_unseen"}
    assert len(splits) == sum(len(t.entries) for t in (*dev.accepted, *held.accepted))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["runs"]
    assert set(manifest) == {"dev", "heldout"}
    assert manifest["dev"]["pools_digest"] != manifest["heldout"]["pools_digest"]


def test_rerunning_a_split_replaces_its_records_and_keeps_the_other_split(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    run(tmp_path, make_pools, make_renderer, fonts_dir, count=10)
    held, out, _ = run(
        tmp_path, make_pools, make_renderer, fonts_dir, split="heldout", count=4, tag="b"
    )
    small, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=3)
    splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))["documents"]
    expected = {e.doc_id for t in (*small.accepted, *held.accepted) for e in t.entries}
    assert set(splits) == expected


# ---- rejection ---------------------------------------------------------------------------


def test_a_render_failure_rejects_the_transaction_and_removes_its_files(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    renderer = make_renderer(
        fail=lambda plan: RenderError("font face failed") if "d000002" in plan.doc_id else None
    )
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=5, renderer=renderer)
    assert [r.transaction_id for r in report.rejected] == ["txn_d000002"]
    rejection = report.rejected[0]
    assert rejection.gate == "render"
    assert rejection.reasons == ("RenderError: font face failed",)
    assert len(report.accepted) == 4
    assert files_of(out, "d000002") == []


def test_a_geometry_defect_rejects_and_a_later_document_failing_rolls_back_the_earlier_ones(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    def overflow(plan, geometry):
        if "d000001" in plan.doc_id and plan.doc_id.startswith("inv_"):
            first = replace(geometry.words[0], x1=9999)
            return replace(geometry, words=(first, *geometry.words[1:]))
        return geometry

    renderer = make_renderer(mutate=overflow)
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=3, renderer=renderer)
    rejection = report.rejected[0]
    assert (rejection.transaction_id, rejection.gate) == ("txn_d000001", "geometry")
    assert rejection.reasons[0].startswith("inv_d000001: OVERFLOW")
    assert any(
        i.startswith("po_d000001") for i in renderer.rendered
    )  # earlier documents were rendered
    assert files_of(out, "d000001") == []  # ...and removed


def test_a_missing_word_box_is_a_geometry_rejection(tmp_path, make_pools, make_renderer, fonts_dir):
    def drop_last(plan, geometry):
        return (
            replace(geometry, words=geometry.words[:-1]) if "d000000" in plan.doc_id else geometry
        )

    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=2,
        renderer=make_renderer(mutate=drop_last),
    )
    assert report.rejected[0].gate == "geometry"
    assert "MISSING_WORD" in report.rejected[0].reasons[0]
    assert files_of(out, "d000000") == []


def test_an_annotation_build_error_is_an_annotation_rejection(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    def boom(*args, **kwargs):
        raise AnnotationBuildError("DOM order differs from the emission order of the plan")

    monkeypatch.setattr(dataset, "build_annotation", boom)
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=2)
    assert len(report.accepted) == 0
    assert {r.gate for r in report.rejected} == {"annotation"}
    assert report.rejected[0].reasons == (
        "AnnotationBuildError: DOM order differs from the emission order of the plan",
    )
    assert [
        p for p in out.rglob("*") if p.is_file() and p.name not in {"splits.json", "manifest.json"}
    ] == []


def test_a_validator_issue_is_an_annotation_rejection(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    monkeypatch.setattr(
        dataset, "validate_annotation", lambda ann: [Issue("VALUE_MISMATCH", "fields.total", "bad")]
    )
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=2)
    assert {r.gate for r in report.rejected} == {"annotation"}
    assert report.rejected[0].reasons[0].endswith("VALUE_MISMATCH fields.total bad")
    assert not (out / "annotations").exists()


def test_a_warning_from_the_annotation_validator_also_rejects_generated_data(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    warning = Issue("AMBIGUOUS_NUMBER_FORMAT", "fields.total", "x", severity="warning")
    monkeypatch.setattr(dataset, "validate_annotation", lambda ann: [warning])
    report, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=1)
    assert len(report.rejected) == 1


def test_a_transaction_level_issue_rejects_and_nothing_is_kept(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    monkeypatch.setattr(
        dataset, "validate_transaction", lambda txn, anns: [Issue("MISSING_ROW_FOR_ITEM", "x", "y")]
    )
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=2)
    assert {r.gate for r in report.rejected} == {"transaction"}
    assert not (out / "annotations").exists() and not (out / "transactions").exists()
    assert files_of(out, "d00000") == []
    splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))["documents"]
    assert splits == {}


def test_the_transaction_gate_receives_every_annotation_of_the_transaction(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    seen = []
    monkeypatch.setattr(
        dataset, "validate_transaction", lambda txn, anns: seen.append((txn, dict(anns))) or []
    )
    run(tmp_path, make_pools, make_renderer, fonts_dir, count=3)
    assert len(seen) == 3
    for txn, stored in seen:
        assert set(stored) == {r.doc_id for r in txn.documents}


def test_long_issue_lists_are_truncated_in_the_reasons(
    tmp_path, make_pools, make_renderer, fonts_dir, monkeypatch
):
    many = [Issue("X", f"p{i}", "m") for i in range(13)]
    monkeypatch.setattr(dataset, "validate_transaction", lambda txn, anns: many)
    report, _, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=1)
    reasons = report.rejected[0].reasons
    assert len(reasons) == 11 and reasons[-1] == "... and 3 more"


def test_rejections_are_recorded_in_the_manifest_and_not_in_splits(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    renderer = make_renderer(
        fail=lambda plan: RenderError("x") if "d000001" in plan.doc_id else None
    )
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=3, renderer=renderer)
    record = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["runs"]["dev"]
    assert record["accepted"] == 2
    assert record["rejected"] == [
        {"transaction_id": "txn_d000001", "gate": "render", "reasons": ["RenderError: x"]}
    ]
    splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))["documents"]
    assert all(v["transaction_id"] != "txn_d000001" for v in splits.values())


def test_removing_a_transactions_files_leaves_other_transactions_alone(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    report, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=2)
    first, second = report.accepted
    remove_transaction_files(out, first.transaction_id, doc_ids_of(first, out))
    assert files_of(out, *doc_ids_of(first, out)) == []
    assert files_of(out, *doc_ids_of(second, out))
    assert (out / "transactions" / f"{second.transaction_id}.json").exists()


def entry(subset="train", txn="t1", template="T1", font="Amiri", pool="pool_dev"):
    return {
        "split": subset,
        "transaction_id": txn,
        "template_id": template,
        "font_id": font,
        "name_pool_id": pool,
        "degradation_level": "clean",
    }


def codes(documents):
    return sorted(i.code for i in check_separation(documents))


def test_a_clean_dataset_has_no_separation_issues():
    documents = {
        "a": entry("train", "t1", "T1"),
        "b": entry("test_seen", "t2", "T3"),
        "c": entry("test_unseen", "t3", "T5", "Cairo", "pool_heldout"),
        "d": entry("test_unseen", "t3", "T6", "NotoSansArabic", "pool_heldout"),
    }
    assert codes(documents) == []


@pytest.mark.parametrize(
    ("documents", "expected"),
    [
        ({"a": entry("train", template="T5")}, ["HELD_OUT_TEMPLATE"]),
        ({"a": entry("validation", font="Cairo")}, ["HELD_OUT_FONT"]),
        ({"a": entry("test_seen", pool="pool_heldout")}, ["HELD_OUT_POOL"]),
        (
            {"a": entry("test_unseen", template="T1", pool="pool_heldout")},
            ["UNSEEN_USES_DEV_TEMPLATE"],
        ),
        (
            {"a": entry("test_unseen", template="T5", pool="pool_dev")},
            ["UNSEEN_USES_DEV_POOL"],
        ),
        ({"a": entry("train", "t1"), "b": entry("validation", "t1")}, ["TRANSACTION_SPLIT"]),
        ({"a": entry("holdout")}, ["UNKNOWN_SUBSET"]),
        ({"a": entry("train", template="T99")}, ["UNKNOWN_TEMPLATE"]),
    ],
)
def test_separation_violations_are_reported(documents, expected):
    assert codes(documents) == expected


def test_the_held_out_template_ids_are_what_the_registry_says():
    assert {t.template_id for t in templates_for("heldout")} == {"T5", "T6", "T8"}
    assert get_template("T5").split == "heldout"


def test_font_hashes_cover_font_files_only_and_change_with_content(fonts_dir):
    hashes = font_hashes(fonts_dir)
    assert set(hashes) == {"Amiri/Amiri-Regular.ttf", "Amiri/Amiri-Bold.ttf"}
    assert hashes == font_hashes(fonts_dir)
    (fonts_dir / "Amiri" / "Amiri-Bold.ttf").write_bytes(b"changed")
    assert font_hashes(fonts_dir)["Amiri/Amiri-Bold.ttf"] != hashes["Amiri/Amiri-Bold.ttf"]
    assert font_hashes(fonts_dir)["Amiri/Amiri-Regular.ttf"] == hashes["Amiri/Amiri-Regular.ttf"]


def test_the_templates_digest_is_stable_and_follows_the_registry(monkeypatch):
    first = templates_digest()
    assert first == templates_digest() and len(first) == 64
    monkeypatch.setattr(dataset, "REGISTRY", dataset.REGISTRY[:-1])
    assert templates_digest() != first


# ---- boundaries and cleanup that the full run does not reach ---------------------------------


@pytest.mark.parametrize(
    ("bucket", "expected"),
    [
        (0, "train"),
        (79, "train"),
        (80, "validation"),
        (89, "validation"),
        (90, "test_seen"),
        (99, "test_seen"),
    ],
)
def test_the_subset_boundaries_are_exact(monkeypatch, bucket, expected):
    monkeypatch.setattr(dataset, "_digest", lambda text: bucket.to_bytes(8, "big") + bytes(24))
    assert subset_for("txn_any", "dev", SEED) == expected


def test_an_unexpected_page_count_is_a_geometry_rejection(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    def extra_page(plan, geometry):
        return replace(geometry, pages=(*geometry.pages, geometry.pages[0]))

    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=1,
        renderer=make_renderer(mutate=extra_page),
    )
    assert report.rejected[0].gate == "geometry"
    assert "PAGE_COUNT" in report.rejected[0].reasons[0]
    assert files_of(out, "d000000") == []


def test_every_page_image_of_a_document_is_removed(tmp_path):
    (tmp_path / "images").mkdir()
    for name in ("x_p0.png", "x_p1.png", "x_p2.png", "xy_p0.png"):
        (tmp_path / "images" / name).write_bytes(b"png")
    remove_transaction_files(tmp_path, "txn_1", ["x"])
    assert [p.name for p in (tmp_path / "images").iterdir()] == ["xy_p0.png"]


def test_the_transaction_file_is_removed_with_its_documents(tmp_path):
    (tmp_path / "transactions").mkdir()
    (tmp_path / "transactions" / "txn_1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "transactions" / "txn_2.json").write_text("{}", encoding="utf-8")
    remove_transaction_files(tmp_path, "txn_1", [])
    assert [p.name for p in (tmp_path / "transactions").iterdir()] == ["txn_2.json"]


def test_arabic_in_a_rejection_reason_is_stored_as_utf8(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    renderer = make_renderer(fail=lambda plan: RenderError("خط غير محمل"))
    _, out, _ = run(tmp_path, make_pools, make_renderer, fonts_dir, count=1, renderer=renderer)
    text = (out / "manifest.json").read_text(encoding="utf-8")
    assert "خط غير محمل" in text and "\\u06" not in text


def test_a_wrapped_word_is_a_geometry_rejection_even_without_any_overlap(
    tmp_path, make_pools, make_renderer, fonts_dir
):
    def wrap_one(plan, geometry):
        if "d000001" not in plan.doc_id:
            return geometry
        words = list(geometry.words)
        words[2] = replace(words[2], lines=2)
        return replace(geometry, words=tuple(words))

    report, out, _ = run(
        tmp_path,
        make_pools,
        make_renderer,
        fonts_dir,
        count=3,
        renderer=make_renderer(mutate=wrap_one),
    )
    assert [(r.transaction_id, r.gate) for r in report.rejected] == [("txn_d000001", "geometry")]
    assert "WRAPPED_WORD" in report.rejected[0].reasons[0]
    assert len(report.accepted) == 2
    assert files_of(out, "d000001") == []


def _pages(make_pools, count):
    config = SamplerConfig(master_seed=SEED)
    for index in range(count):
        sampled = sample_transaction(index, config, make_pools())
        templates = assign_document_templates(sampled, SEED)
        for ref in sampled.transaction.documents:
            yield build_document_html(
                sampled.documents[ref.doc_id], templates[ref.doc_id], "file:///fonts", SEED
            )


def test_left_to_right_isolates_are_forced_to_written_order_so_the_image_matches_the_text(
    make_pools,
):
    # Without the override, hyphen-separated Arabic-Indic groups ("GRN-٢٠٢٦-٠٠٠٠٥-١") are
    # displayed in reverse group order, so the picture and the annotation would disagree.
    plan = next(_pages(make_pools, 1))
    assert 'bdi[dir="ltr"] { unicode-bidi: isolate-override }' in plan.html


def test_no_left_to_right_isolate_contains_an_arabic_letter_so_the_override_is_safe(make_pools):
    checked = 0
    for plan in _pages(make_pools, 25):
        for content in re.findall(r'<bdi dir="ltr">(.*?)</bdi>', plan.html):
            text = re.sub(r"<[^>]+>", "", content)
            checked += 1
            assert not [c for c in text if unicodedata.bidirectional(c) in {"AL", "R"}], text
    assert checked > 200

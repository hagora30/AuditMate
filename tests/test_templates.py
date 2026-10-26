import random
from pathlib import Path

import pytest

from auditmate.generator.templates import (
    FONT_FILES,
    HELD_OUT_FONTS,
    MIN_LAYOUT_DISTANCE,
    REGISTRY,
    assign_templates,
    get_template,
    layout_distance,
    templates_for,
)

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def test_registry_has_six_templates_four_development_two_held_out():
    assert [t.template_id for t in REGISTRY] == ["T1", "T2", "T3", "T4", "T5", "T6"]
    assert [t.template_id for t in templates_for("dev")] == ["T1", "T2", "T3", "T4"]
    assert [t.template_id for t in templates_for("heldout")] == ["T5", "T6"]
    assert len({t.template_id for t in REGISTRY}) == 6


def test_every_held_out_template_differs_from_every_development_template():
    for held in templates_for("heldout"):
        for dev in templates_for("dev"):
            assert layout_distance(held, dev) >= MIN_LAYOUT_DISTANCE, (
                held.template_id,
                dev.template_id,
            )


def test_layout_distance_is_symmetric_zero_on_itself_and_ignores_the_font():
    a, b = REGISTRY[0], REGISTRY[1]
    assert layout_distance(a, a) == 0
    assert layout_distance(a, b) == layout_distance(b, a) > 0
    same_layout_other_font = type(a)(**{**a.__dict__, "template_id": "X", "font": "Cairo"})
    assert layout_distance(a, same_layout_other_font) == 0


def test_fonts_unseen_template_and_unseen_font_effects_can_be_separated():
    t5, t6 = get_template("T5"), get_template("T6")
    assert t5.font in HELD_OUT_FONTS and t6.font not in HELD_OUT_FONTS
    assert all(t.font not in HELD_OUT_FONTS for t in templates_for("dev"))
    assert {t.font for t in REGISTRY} <= set(FONT_FILES)


def test_axes_cover_each_option_across_development_templates():
    dev = templates_for("dev")
    assert {t.header for t in dev} == {"start", "end", "center"}
    assert {t.table_style for t in dev} == {"ruled", "zebra", "unruled"}
    assert {t.totals for t in dev} == {"start", "end", "inline"}
    assert {t.columns for t in dev} == {"standard", "price_first", "compact"}
    assert {t.tax_column for t in dev} == {True, False}
    assert {t.stamp for t in dev} == {True, False}
    assert {t.meta_layout for t in dev} == {"table", "list"}


def test_assignment_stays_inside_the_split_and_is_deterministic():
    for split, expected in (("dev", {"T1", "T2", "T3", "T4"}), ("heldout", {"T5", "T6"})):
        seen = set()
        for seed in range(100):
            po, vendor = assign_templates(random.Random(seed), split)
            seen |= {po.template_id, vendor.template_id}
        assert seen == expected
    a = assign_templates(random.Random(5), "dev")
    assert a == assign_templates(random.Random(5), "dev")


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        templates_for("validation")


def test_row_capacities_are_sensible():
    for t in REGISTRY:
        assert 4 <= t.rows_first <= 12 and t.rows_next >= t.rows_first


@pytest.mark.skipif(not FONTS.exists(), reason="assets/fonts is not present")
def test_every_template_font_has_regular_and_bold_files_with_licence():
    for family in {t.font for t in REGISTRY}:
        for style in ("Regular", "Bold"):
            assert (FONTS / family / f"{family}-{style}.ttf").is_file()
        assert (FONTS / family / "OFL.txt").is_file()

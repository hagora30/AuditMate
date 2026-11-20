from __future__ import annotations

import dataclasses
import json
import statistics

import pytest

from auditmate.generator.degrade_spec import (
    BED_FILLS,
    DEFAULT_LEVELS,
    FILL_RGB,
    LEVELS,
    DegradationConfig,
    LevelSpec,
    PageParams,
    ScannerProfile,
    assign_level,
    config_digest,
    derive_seed,
    rng_for,
    sample_page_params,
    sample_scanner_profile,
)

CFG = DegradationConfig()
SIZE = (1654, 2340)
NON_CLEAN = ("mild", "moderate", "severe")


def profiles(level, n=500, config=CFG, seed=1):
    return [sample_scanner_profile(config, level, seed, f"doc{i}") for i in range(n)]


def pages(level, n=1500, anchors=(), config=CFG, seed=1):
    return [sample_page_params(config, level, seed, f"doc{i}", 0, SIZE, anchors) for i in range(n)]


def share(items, predicate):
    return sum(1 for item in items if predicate(item)) / len(items)


# ---- configuration -------------------------------------------------------------------------


def test_the_default_config_covers_every_level_and_its_weights_sum_to_one():
    assert set(CFG.levels) == set(LEVELS) == set(DEFAULT_LEVELS)
    assert CFG.level_weights == {"clean": 0.15, "mild": 0.30, "moderate": 0.35, "severe": 0.20}
    assert sum(CFG.level_weights.values()) == pytest.approx(1.0)
    assert CFG.levels["clean"] == LevelSpec()


@pytest.mark.parametrize(
    "weights",
    [{"extreme": 1.0}, {"mild": -0.1, "severe": 1.0}, {"mild": 0.0}, {}],
)
def test_invalid_level_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        DegradationConfig(level_weights=weights)


def test_every_level_must_be_defined():
    levels = {k: v for k, v in DEFAULT_LEVELS.items() if k != "severe"}
    with pytest.raises(ValueError, match="levels must define exactly"):
        DegradationConfig(levels=levels)


@pytest.mark.parametrize(
    "bad",
    [
        {"stamp_p": 1.2},
        {"fold_vertical_share": -0.1},
        {"blur_sigma": (2.0, 1.0)},
        {"jpeg_quality": (60, 101)},
        {"jpeg_quality": (0, 50)},
        {"rotation_sigma": -1.0},
        {"scale_range": (0.0, 1.0)},
        {"gamma": (0.0, 1.0)},
        {"bed_fill_weights": {"lava": 1.0}},
        {"bed_fill_weights": {"white": 0.0}},
        {"bed_fill_weights": {"white": -1.0, "dark_grey": 2.0}},
        {"stamp_size": (-2, -1)},
        {"stamp_opacity": (1.1, 1.2)},
        {"fold_width": (0, 4)},
        {"fold_darkening": (-0.1, 0.2)},
        {"binarize_jitter": -1},
    ],
)
def test_invalid_level_specs_are_rejected(bad):
    with pytest.raises(ValueError):
        LevelSpec(**bad)


def test_unknown_spec_fields_are_rejected():
    with pytest.raises(ValueError):
        LevelSpec(sepia=1.0)


def test_severity_never_decreases_from_mild_to_severe():
    mild, moderate, severe = (DEFAULT_LEVELS[k] for k in NON_CLEAN)
    for name in (
        "rotation_max",
        "translation_max",
        "perspective_sigma",
        "shadow_darkness_max",
        "contrast_max",
        "brightness_max",
        "mottling_max",
        "paper_tint_max",
        "stamp_p",
        "scribble_p",
        "fold_p",
        "shadow_p",
        "blur_p",
        "resolution_p",
        "saltpepper_p",
    ):
        assert getattr(mild, name) <= getattr(moderate, name) <= getattr(severe, name), name
    for name in ("blur_sigma", "noise_sigma", "resolution_factor"):
        lows = [getattr(s, name)[0] for s in (mild, moderate, severe)]
        highs = [getattr(s, name)[1] for s in (mild, moderate, severe)]
        assert lows == sorted(lows, reverse=name == "resolution_factor") and highs == sorted(
            highs, reverse=name == "resolution_factor"
        ), name
    assert mild.jpeg_quality[1] > moderate.jpeg_quality[1] > severe.jpeg_quality[1]


def test_the_config_digest_is_stable_and_follows_the_config():
    assert config_digest(CFG) == config_digest(DegradationConfig())
    assert len(config_digest(CFG)) == 64
    changed = DegradationConfig(level_weights={"clean": 1.0})
    assert config_digest(changed) != config_digest(CFG)
    tuned = DegradationConfig(levels={**DEFAULT_LEVELS, "mild": LevelSpec(stamp_p=0.5)})
    assert config_digest(tuned) != config_digest(CFG)


# ---- seeds and levels ----------------------------------------------------------------------


def test_every_component_of_a_seed_matters():
    base = derive_seed(1, "doc", 0, "blur", 0)
    assert base == derive_seed(1, "doc", 0, "blur", 0)
    others = [
        derive_seed(2, "doc", 0, "blur", 0),
        derive_seed(1, "dox", 0, "blur", 0),
        derive_seed(1, "doc", 1, "blur", 0),
        derive_seed(1, "doc", None, "blur", 0),
        derive_seed(1, "doc", 0, "noise", 0),
        derive_seed(1, "doc", 0, "blur", 1),
    ]
    assert len({base, *others}) == 7
    assert rng_for(1, "doc", 0, "blur").random() == rng_for(1, "doc", 0, "blur").random()


def test_levels_are_assigned_deterministically_by_document_id():
    ids = [f"doc{i}" for i in range(300)]
    first = [assign_level(7, i, CFG.level_weights) for i in ids]
    assert first == [assign_level(7, i, CFG.level_weights) for i in ids]
    assert first != [assign_level(8, i, CFG.level_weights) for i in ids]


def test_level_shares_follow_the_weights():
    counts = {k: 0 for k in LEVELS}
    for i in range(6000):
        counts[assign_level(3, f"doc{i}", CFG.level_weights)] += 1
    for level, weight in CFG.level_weights.items():
        assert counts[level] / 6000 == pytest.approx(weight, abs=0.03), level


def test_a_zero_weight_level_is_never_assigned_and_one_level_can_be_forced():
    weights = {"clean": 0.0, "mild": 1.0, "moderate": 0.0, "severe": 0.0}
    assert {assign_level(1, f"doc{i}", weights) for i in range(200)} == {"mild"}


# ---- scanner profile -----------------------------------------------------------------------


def test_a_clean_profile_changes_nothing_and_stays_lossless():
    profile = sample_scanner_profile(CFG, "clean", 1, "doc")
    assert profile == ScannerProfile(level="clean") and profile.is_clean
    assert profile.jpeg_quality is None and profile.blur_sigma == 0 and profile.contrast == 1


@pytest.mark.parametrize("level", NON_CLEAN)
def test_every_profile_value_stays_inside_its_level_ranges(level):
    spec = DEFAULT_LEVELS[level]
    for p in profiles(level):
        assert p.level == level and not p.is_clean
        assert p.blur_sigma == 0 or spec.blur_sigma[0] <= p.blur_sigma <= spec.blur_sigma[1]
        assert spec.noise_sigma[0] <= p.noise_sigma <= spec.noise_sigma[1]
        assert spec.jpeg_quality[0] <= p.jpeg_quality <= spec.jpeg_quality[1]
        assert 1 - spec.contrast_max <= p.contrast <= 1 + spec.contrast_max
        assert abs(p.brightness) <= spec.brightness_max
        assert spec.gamma[0] <= p.gamma <= spec.gamma[1]
        assert 0 <= p.tint_strength <= spec.paper_tint_max
        assert 0 <= p.mottling_amplitude <= spec.mottling_max
        assert 0 <= p.saltpepper_density <= spec.saltpepper_density_max
        assert p.tint_kind in {None, "warm", "grey"} and (p.tint_kind is None) == (
            p.tint_strength == 0 or p.tint_kind is None
        )
        if p.resolution_factor is not None:
            assert spec.resolution_factor[0] <= p.resolution_factor <= spec.resolution_factor[1]
        if p.motion_blur is not None:
            length, angle = p.motion_blur
            assert spec.motion_length[0] <= length <= spec.motion_length[1] and 0 <= angle <= 180
        if p.binarize_threshold is not None:
            assert abs(p.binarize_threshold - 128) <= spec.binarize_jitter


def test_operation_probabilities_are_honoured():
    mild, moderate, severe = (profiles(level, 2000) for level in NON_CLEAN)
    assert share(moderate, lambda p: p.blur_sigma > 0) == 1.0
    assert share(mild, lambda p: p.blur_sigma > 0) == pytest.approx(0.6, abs=0.04)
    assert share(severe, lambda p: p.motion_blur is not None) == pytest.approx(0.2, abs=0.04)
    assert share(severe, lambda p: p.binarize_threshold is not None) == pytest.approx(
        0.08, abs=0.03
    )
    assert share(mild, lambda p: p.grayscale) == pytest.approx(0.15, abs=0.04)
    assert share(mild, lambda p: p.resolution_factor is not None) == 0.0
    assert share(moderate, lambda p: p.resolution_factor is not None) == pytest.approx(
        0.3, abs=0.04
    )
    assert share(severe, lambda p: p.saltpepper_density > 0) == pytest.approx(0.4, abs=0.04)


def test_severe_contrast_is_skewed_toward_faded_print():
    severe = profiles("severe", 2000)
    assert share(severe, lambda p: p.contrast < 1) == pytest.approx(0.8, abs=0.04)
    moderate = profiles("moderate", 2000)
    assert share(moderate, lambda p: p.contrast < 1) == pytest.approx(0.5, abs=0.05)


def test_higher_levels_are_harsher_on_average():
    means = {
        level: {
            "blur": statistics.mean(p.blur_sigma for p in profiles(level)),
            "noise": statistics.mean(p.noise_sigma for p in profiles(level)),
            "quality": statistics.mean(p.jpeg_quality for p in profiles(level)),
        }
        for level in NON_CLEAN
    }
    for a, b in (("mild", "moderate"), ("moderate", "severe")):
        assert means[a]["blur"] < means[b]["blur"]
        assert means[a]["noise"] < means[b]["noise"]
        assert means[a]["quality"] > means[b]["quality"]


def test_profiles_are_deterministic_and_depend_on_seed_and_document():
    a = sample_scanner_profile(CFG, "severe", 1, "doc")
    assert a == sample_scanner_profile(CFG, "severe", 1, "doc")
    assert a != sample_scanner_profile(CFG, "severe", 2, "doc")
    assert a != sample_scanner_profile(CFG, "severe", 1, "other")


def test_retuning_one_operation_leaves_every_other_parameter_unchanged():
    tuned_levels = {
        **DEFAULT_LEVELS,
        "moderate": DEFAULT_LEVELS["moderate"].model_copy(update={"blur_sigma": (5.0, 6.0)}),
    }
    tuned = DegradationConfig(levels=tuned_levels)
    for i in range(50):
        a = sample_scanner_profile(CFG, "moderate", 4, f"doc{i}")
        b = sample_scanner_profile(tuned, "moderate", 4, f"doc{i}")
        assert a.blur_sigma != b.blur_sigma and 5.0 <= b.blur_sigma <= 6.0
        assert dataclasses.replace(a, blur_sigma=0) == dataclasses.replace(b, blur_sigma=0)


# ---- page parameters ---------------------------------------------------------------------------


def test_a_clean_page_has_the_identity_placement_and_no_damage():
    page = sample_page_params(CFG, "clean", 1, "doc", 2, SIZE, anchors=[(1, 1, 50, 50)])
    assert page == PageParams(page=2) and page.is_identity
    assert not (page.folds or page.stamps or page.scribbles or page.shadow)


@pytest.mark.parametrize("level", NON_CLEAN)
def test_placement_stays_inside_the_level_limits(level):
    spec = DEFAULT_LEVELS[level]
    limit = 3 * spec.perspective_sigma * SIZE[0]
    for p in pages(level):
        assert abs(p.rotation_deg) <= spec.rotation_max
        assert all(abs(t) <= spec.translation_max for t in p.translation)
        assert spec.scale_range[0] <= p.scale <= spec.scale_range[1]
        assert len(p.corner_offsets) == 4
        assert all(abs(v) <= limit + 1e-9 for pair in p.corner_offsets for v in pair)
        assert p.fill in {FILL_RGB[k] for k in BED_FILLS}


def test_rotation_is_centred_and_grows_with_the_level():
    spreads = {}
    for level in NON_CLEAN:
        rotations = [p.rotation_deg for p in pages(level, 1500)]
        assert statistics.mean(rotations) == pytest.approx(0, abs=0.15)
        assert min(rotations) < 0 < max(rotations)
        spreads[level] = statistics.mean(abs(r) for r in rotations)
    assert spreads["mild"] < spreads["moderate"] < spreads["severe"]


def test_the_scanner_bed_is_darker_more_often_when_severe():
    dark = FILL_RGB["dark_grey"]
    assert (
        share(pages("severe"), lambda p: p.fill == dark)
        > share(pages("mild"), lambda p: p.fill == dark) + 0.1
    )


def test_damage_probabilities_are_honoured():
    mild, severe = pages("mild", 3000), pages("severe", 3000)
    assert share(mild, lambda p: bool(p.stamps)) == pytest.approx(0.05, abs=0.025)
    assert share(severe, lambda p: bool(p.stamps)) == pytest.approx(0.40, abs=0.05)
    assert share(severe, lambda p: bool(p.scribbles)) == pytest.approx(0.30, abs=0.05)
    assert share(severe, lambda p: bool(p.folds)) == pytest.approx(0.30, abs=0.05)
    assert share(severe, lambda p: p.shadow is not None) == pytest.approx(0.50, abs=0.05)


def test_damage_values_stay_inside_their_ranges():
    spec = DEFAULT_LEVELS["severe"]
    seen = {"stamp": 0, "scribble": 0, "fold": 0, "shadow": 0}
    for p in pages("severe", 1500):
        for s in p.stamps:
            seen["stamp"] += 1
            assert spec.stamp_size[0] <= s.size <= spec.stamp_size[1]
            assert spec.stamp_opacity[0] <= s.opacity <= spec.stamp_opacity[1]
            assert s.kind in {"ring", "box"} and abs(s.angle) <= 25
        assert len(p.stamps) <= spec.stamp_count[1]
        for stroke in p.scribbles:
            seen["scribble"] += 1
            assert (
                len(stroke.points) == 4
                and spec.scribble_width[0] <= stroke.width <= spec.scribble_width[1]
            )
        for fold in p.folds:
            seen["fold"] += 1
            assert fold.orientation in {"horizontal", "vertical"}
            assert spec.fold_width[0] <= fold.width <= spec.fold_width[1]
            assert spec.fold_darkening[0] <= fold.darkening <= spec.fold_darkening[1]
            assert 0.25 <= fold.position <= 0.7
        if p.shadow:
            seen["shadow"] += 1
            assert p.shadow.edge in {"left", "right", "top", "bottom"}
            assert spec.shadow_width[0] <= p.shadow.width <= spec.shadow_width[1]
            assert 0.4 * spec.shadow_darkness_max <= p.shadow.darkness <= spec.shadow_darkness_max
    assert all(count > 20 for count in seen.values())


def test_most_folds_are_horizontal():
    folds = [f for p in pages("severe", 3000) for f in p.folds]
    assert share(folds, lambda f: f.orientation == "horizontal") == pytest.approx(0.9, abs=0.06)


def test_stamps_are_placed_over_text_when_anchors_exist():
    anchors = [(100, 100, 300, 140), (900, 1500, 1100, 1540)]
    stamps = [s for p in pages("severe", 2000, anchors=anchors) for s in p.stamps]
    over = [s for s in stamps if s.over_text]
    assert share(stamps, lambda s: s.over_text) == pytest.approx(0.6, abs=0.06)
    for s in over:
        assert any(
            x0 - 31 <= s.center[0] <= x1 + 31 and y0 - 31 <= s.center[1] <= y1 + 31
            for x0, y0, x1, y1 in anchors
        )


def test_no_stamp_claims_to_cover_text_when_there_are_no_anchors():
    stamps = [s for p in pages("severe", 1500) for s in p.stamps]
    assert stamps and not any(s.over_text for s in stamps)


def test_a_new_attempt_redraws_only_the_placement():
    anchors = [(100, 100, 300, 140)]
    for i in range(40):
        a = sample_page_params(CFG, "severe", 1, f"doc{i}", 0, SIZE, anchors, attempt=0)
        b = sample_page_params(CFG, "severe", 1, f"doc{i}", 0, SIZE, anchors, attempt=1)
        assert (a.rotation_deg, a.translation, a.corner_offsets) != (
            b.rotation_deg,
            b.translation,
            b.corner_offsets,
        )
        assert (a.fill, a.folds, a.stamps, a.scribbles, a.shadow) == (
            b.fill,
            b.folds,
            b.stamps,
            b.scribbles,
            b.shadow,
        )
        assert (a.attempt, b.attempt) == (0, 1)
        assert a == sample_page_params(CFG, "severe", 1, f"doc{i}", 0, SIZE, anchors, attempt=0)


def test_pages_of_one_document_are_sampled_independently():
    a = sample_page_params(CFG, "severe", 1, "doc", 0, SIZE)
    b = sample_page_params(CFG, "severe", 1, "doc", 1, SIZE)
    assert a.rotation_deg != b.rotation_deg and (a.page, b.page) == (0, 1)


def test_sampled_values_serialise_to_json_for_the_sidecar():
    anchors = [(100, 100, 300, 140)]
    page = next(
        p for p in pages("severe", 200, anchors=anchors) if p.stamps and p.folds and p.shadow
    )
    for value in (page, sample_scanner_profile(CFG, "severe", 1, "doc")):
        text = json.dumps(dataclasses.asdict(value))
        assert (
            json.loads(text)["level" if isinstance(value, ScannerProfile) else "page"] is not None
        )


def test_pinned_draws_guard_the_random_streams():
    weights = CFG.level_weights
    assert assign_level(2026, "inv_d000001", weights) == "mild"
    assert assign_level(2026, "po_d000001", weights) == "mild"
    assert assign_level(2026, "dlv_d000001a", weights) == "clean"
    profile = sample_scanner_profile(CFG, "severe", 2026, "inv_d000001")
    assert profile.blur_sigma == pytest.approx(1.3145, abs=1e-3)
    assert profile.noise_sigma == pytest.approx(9.4258, abs=1e-3)
    assert profile.jpeg_quality == 56
    page = sample_page_params(CFG, "severe", 2026, "inv_d000001", 0, SIZE)
    assert page.rotation_deg == pytest.approx(-2.14706, abs=1e-4)
    assert page.scale == pytest.approx(0.96923, abs=1e-4)
    assert config_digest(CFG).startswith("29cc6ded5cd44cdc")

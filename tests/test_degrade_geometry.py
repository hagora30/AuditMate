from __future__ import annotations

import math
import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from auditmate.generator.degrade_geometry import (
    EPS,
    TransformedBox,
    apply_homography,
    box_mask,
    fits,
    homography_record,
    mask_coverage,
    page_homography,
    pil_coefficients,
    plan_geometry,
    similarity_matrix,
    solve_homography,
    transform_words,
    word_ink_mask,
)
from auditmate.generator.degrade_spec import DegradationConfig, PageParams, sample_page_params
from auditmate.generator.geometry import PageSize, WordBox

SIZE = PageSize(1654, 2340)
CX, CY = SIZE.width / 2, SIZE.height / 2
CFG = DegradationConfig()
NEAREST, BILINEAR = Image.Resampling.NEAREST, Image.Resampling.BILINEAR


def word(i, x0, y0, x1, y1):
    return WordBox(f"w{i}", 0, x0, y0, x1, y1)


def point(matrix, x, y):
    return apply_homography(matrix, np.array([[x, y]]))[0]


# ---- similarity ----


def test_identity_params_give_the_identity_matrix():
    assert np.allclose(similarity_matrix(PageParams(0), SIZE), np.eye(3))


def test_the_page_centre_moves_only_by_the_translation():
    params = PageParams(0, rotation_deg=17.0, scale=0.93, translation=(10.0, -20.0))
    assert np.allclose(point(similarity_matrix(params, SIZE), CX, CY), (CX + 10, CY - 20))


def test_positive_rotation_is_clockwise_on_screen():
    matrix = similarity_matrix(PageParams(0, rotation_deg=90.0), SIZE)
    assert np.allclose(point(matrix, CX + 100, CY), (CX, CY + 100))
    assert np.allclose(point(matrix, CX, CY + 100), (CX - 100, CY))


def test_scale_acts_about_the_centre_and_extra_scale_multiplies_it():
    matrix = similarity_matrix(PageParams(0, scale=0.5), SIZE)
    assert np.allclose(point(matrix, CX + 100, CY), (CX + 50, CY))
    both = similarity_matrix(PageParams(0, scale=0.9), SIZE, extra_scale=0.5)
    assert np.allclose(point(both, CX + 100, CY), (CX + 45, CY))


def test_translation_is_applied_after_rotation_and_scale():
    params = PageParams(0, rotation_deg=90.0, scale=2.0, translation=(7.0, 3.0))
    assert np.allclose(point(similarity_matrix(params, SIZE), CX + 10, CY), (CX + 7, CY + 23))


# ---- homography ----

TRUE_H = np.array([[1.02, 0.03, 12.0], [-0.02, 0.98, -7.0], [2e-6, -1e-6, 1.0]])
CORNERS = np.array([[0, 0], [1654, 0], [1654, 2340], [0, 2340]], dtype=float)


def test_a_homography_is_recovered_from_four_correspondences():
    solved = solve_homography(CORNERS, apply_homography(TRUE_H, CORNERS))
    assert np.allclose(solved, TRUE_H, atol=1e-9)
    probe = np.array([[300.0, 400.0], [1200.5, 2000.25]])
    assert np.allclose(apply_homography(solved, probe), apply_homography(TRUE_H, probe))


def test_identical_points_give_the_identity():
    assert np.allclose(solve_homography(CORNERS, CORNERS), np.eye(3))


def test_collinear_points_cannot_define_a_homography():
    line = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    with pytest.raises(np.linalg.LinAlgError):
        solve_homography(line, CORNERS)


def test_applying_a_homography_and_its_inverse_returns_the_points():
    points = np.array([[10.0, 20.0], [1500.0, 2200.0], [827.0, 1170.0]])
    back = apply_homography(np.linalg.inv(TRUE_H), apply_homography(TRUE_H, points))
    assert np.allclose(back, points)


def test_the_page_homography_is_exactly_the_identity_for_identity_params():
    assert np.array_equal(page_homography(PageParams(0), SIZE), np.eye(3))


def test_without_perspective_the_page_homography_is_the_similarity():
    params = PageParams(0, rotation_deg=2.5, translation=(4.0, -3.0), scale=0.99)
    assert np.array_equal(page_homography(params, SIZE), similarity_matrix(params, SIZE))


def test_perspective_offsets_move_each_page_corner_by_exactly_that_much():
    offsets = ((3.0, 2.0), (-4.0, 1.0), (2.0, -5.0), (-1.0, 4.0))
    params = PageParams(0, rotation_deg=1.5, translation=(6.0, -2.0), corner_offsets=offsets)
    base = apply_homography(similarity_matrix(params, SIZE), CORNERS)
    moved = apply_homography(page_homography(params, SIZE), CORNERS)
    assert np.allclose(moved - base, np.array(offsets), atol=1e-6)


def test_extra_scale_shrinks_the_page_about_its_centre():
    params = PageParams(0, corner_offsets=((2.0, 0.0),) * 4)
    full = point(page_homography(params, SIZE), 100, 100)
    smaller = point(page_homography(params, SIZE, 0.9), 100, 100)
    assert np.hypot(smaller[0] - CX, smaller[1] - CY) < np.hypot(full[0] - CX, full[1] - CY)


def test_pil_coefficients_are_the_inverse_map_with_the_last_term_fixed_to_one():
    assert pil_coefficients(np.eye(3)) == pytest.approx((1, 0, 0, 0, 1, 0, 0, 0))
    shift = pil_coefficients(page_homography(PageParams(0, translation=(10.0, 7.0)), SIZE))
    assert shift == pytest.approx((1, 0, -10, 0, 1, -7, 0, 0))
    a, b, c, d, e, f, g, h = pil_coefficients(TRUE_H)
    x, y = 640.0, 910.0
    u, v = point(TRUE_H, x, y)
    assert (
        (a * u + b * v + c) / (g * u + h * v + 1),
        (d * u + e * v + f) / (g * u + h * v + 1),
    ) == pytest.approx((x, y))


def test_the_homography_record_is_nine_floats_in_row_major_order():
    record = homography_record(TRUE_H)
    assert len(record) == 9 and all(type(v) is float for v in record)
    assert np.array_equal(np.array(record).reshape(3, 3), TRUE_H)


# ---- word boxes ----


def test_identity_leaves_every_box_and_quad_unchanged():
    words = [word(1, 100, 200, 260, 236), word(2, 300, 90, 340, 120)]
    boxes = transform_words(np.eye(3), words, SIZE)
    assert [b.id for b in boxes] == ["w1", "w2"]
    assert [b.bbox for b in boxes] == [(100, 200, 260, 236), (300, 90, 340, 120)]
    assert boxes[0].quad == (100.0, 200.0, 260.0, 200.0, 260.0, 236.0, 100.0, 236.0)
    assert all(b.inflation == pytest.approx(1.0) and b.visible_fraction == 1.0 for b in boxes)


def test_no_words_give_no_boxes():
    assert transform_words(np.eye(3), [], SIZE) == []


def test_a_whole_pixel_translation_moves_the_box_exactly():
    matrix = page_homography(PageParams(0, translation=(10.0, 7.0)), SIZE)
    (box,) = transform_words(matrix, [word(1, 100, 200, 260, 236)], SIZE)
    assert box.bbox == (110, 207, 270, 243) and box.inflation == pytest.approx(1.0)


def test_floating_point_noise_does_not_widen_a_box():
    noisy = page_homography(PageParams(0, rotation_deg=360.0, translation=(10.0, 7.0)), SIZE)
    (box,) = transform_words(noisy, [word(1, 100, 200, 260, 236)], SIZE)
    assert box.bbox == (110, 207, 270, 243)


def test_a_rotated_box_is_the_outward_rounded_bound_of_its_quadrilateral():
    matrix = page_homography(PageParams(0, rotation_deg=3.0), SIZE)
    words = [word(1, 600, 1100, 760, 1134)]
    (box,) = transform_words(matrix, words, SIZE)
    quad = np.array(box.quad).reshape(4, 2)
    assert box.bbox == (
        math.floor(quad[:, 0].min() + EPS), math.floor(quad[:, 1].min() + EPS),
        math.ceil(quad[:, 0].max() - EPS), math.ceil(quad[:, 1].max() - EPS),
    )  # fmt: skip
    assert box.inflation > 1.0


def test_inflation_follows_the_geometry_of_a_rotated_rectangle():
    w, h = 160.0, 34.0
    box_at_centre = word(1, int(CX - w / 2), int(CY - h / 2), int(CX + w / 2), int(CY + h / 2))
    previous = 1.0
    for degrees in (1.0, 2.0, 4.0):
        theta = math.radians(degrees)
        matrix = page_homography(PageParams(0, rotation_deg=degrees), SIZE)
        (box,) = transform_words(matrix, [box_at_centre], SIZE)
        expected = (
            (w * math.cos(theta) + h * math.sin(theta))
            * (w * math.sin(theta) + h * math.cos(theta))
            / (w * h)
        )
        assert box.inflation == pytest.approx(expected, rel=1e-3)
        assert box.inflation > previous
        previous = box.inflation


def test_every_transformed_corner_lies_inside_its_box():
    rng = random.Random(3)
    words = [word(i, rng.randint(100, 1300), rng.randint(100, 2100), 0, 0) for i in range(30)]
    words = [
        word(w.id[1:], w.x0, w.y0, w.x0 + rng.randint(30, 200), w.y0 + rng.randint(14, 40))
        for w in words
    ]
    for i in range(20):
        params = sample_page_params(CFG, "severe", 1, f"doc{i}", 0, (SIZE.width, SIZE.height))
        matrix = page_homography(params, SIZE)
        for box in transform_words(matrix, words, SIZE):
            x0, y0, x1, y1 = box.bbox
            for x, y in np.array(box.quad).reshape(4, 2):
                assert x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6


def test_a_box_that_leaves_the_canvas_is_clipped_and_its_visible_share_reported():
    matrix = page_homography(PageParams(0, translation=(-50.0, 0.0)), SIZE)
    (box,) = transform_words(matrix, [word(1, 10, 100, 110, 140)], SIZE)
    assert box.bbox == (0, 100, 60, 140) and box.visible_fraction == pytest.approx(0.6)


def test_a_box_wholly_outside_the_canvas_has_no_visible_share():
    matrix = page_homography(PageParams(0, translation=(-500.0, 0.0)), SIZE)
    (box,) = transform_words(matrix, [word(1, 10, 100, 110, 140)], SIZE)
    assert box.bbox == (0, 0, 0, 0) and box.visible_fraction == 0.0


# ---- fitting the page ----

CONTENT = [
    word(1, 98, 90, 400, 130),
    word(2, 1226, 90, 1526, 130),
    word(3, 98, 2010, 400, 2050),
    word(4, 1226, 2010, 1526, 2050),
]


def test_a_box_exactly_at_the_margin_fits_and_one_pixel_closer_does_not():
    assert fits(np.eye(3), [word(1, 6, 6, 1648, 2334)], SIZE, margin=6)
    assert not fits(np.eye(3), [word(1, 5, 6, 1648, 2334)], SIZE, margin=6)
    assert not fits(np.eye(3), [word(1, 6, 6, 1649, 2334)], SIZE, margin=6)
    assert not fits(np.eye(3), [word(1, 6, 5, 1648, 2334)], SIZE, margin=6)
    assert not fits(np.eye(3), [word(1, 6, 6, 1648, 2335)], SIZE, margin=6)
    assert fits(np.eye(3), [], SIZE, margin=6)


def test_identity_needs_no_shrinking():
    plan = plan_geometry(PageParams(0), CONTENT, SIZE)
    assert plan.ok and plan.fit_scale == 1.0 and np.array_equal(plan.homography, np.eye(3))


def test_the_page_is_shrunk_just_enough_to_fit():
    words = [word(1, 1540, 500, 1640, 540)]
    plan = plan_geometry(PageParams(0, translation=(20.0, 0.0)), words, SIZE)
    expected = (1648 - 20 - CX) / (1640 - CX)
    assert plan.ok and plan.fit_scale == pytest.approx(expected, abs=1e-4)
    assert fits(plan.homography, words, SIZE, margin=6)
    assert not fits(
        page_homography(PageParams(0, translation=(20.0, 0.0)), SIZE, plan.fit_scale + 1e-3),
        words,
        SIZE,
        6,
    )


def test_a_page_that_cannot_fit_within_the_smallest_scale_is_reported_not_forced():
    words = [word(1, 1540, 500, 1640, 540)]
    plan = plan_geometry(PageParams(0, translation=(100.0, 0.0)), words, SIZE)
    assert not plan.ok and plan.fit_scale == 0.94
    assert plan_geometry(PageParams(0, translation=(100.0, 0.0)), words, SIZE, min_scale=0.8).ok


def test_the_measured_page_margins_take_five_degrees_without_shrinking():
    for degrees in (-5.0, -3.0, 3.0, 5.0):
        plan = plan_geometry(PageParams(0, rotation_deg=degrees), CONTENT, SIZE)
        assert plan.ok and plan.fit_scale == 1.0, degrees


def test_more_rotation_never_needs_less_shrinking():
    scales = [
        plan_geometry(PageParams(0, rotation_deg=d), CONTENT, SIZE).fit_scale
        for d in (5.0, 7.0, 8.0, 9.0)
    ]
    assert scales == sorted(scales, reverse=True) and scales[-1] < 1.0


def test_a_plan_always_fits_when_it_says_ok():
    for i in range(30):
        params = sample_page_params(CFG, "severe", 2, f"doc{i}", 0, (SIZE.width, SIZE.height))
        plan = plan_geometry(params, CONTENT, SIZE)
        assert plan.ok and fits(plan.homography, CONTENT, SIZE, margin=6)


# ---- Pillow agrees with the maths ----

PLACEMENTS = {
    "whole-pixel translation": PageParams(0, translation=(10.0, 7.0)),
    "rotation": PageParams(0, rotation_deg=3.0),
    "rotation and shift": PageParams(0, rotation_deg=-2.0, translation=(5.0, -4.0)),
    "scale": PageParams(0, scale=0.96),
    "perspective": PageParams(
        0, corner_offsets=((3.0, 2.0), (-4.0, 1.0), (2.0, -5.0), (-1.0, 4.0))
    ),
    "everything": PageParams(
        0,
        rotation_deg=1.7,
        translation=(-6.0, 9.0),
        scale=0.985,
        corner_offsets=((2.0, -1.0), (-3.0, 2.0), (1.0, 4.0), (-2.0, -3.0)),
    ),
}


def warp(image, params, resample):
    coefficients = pil_coefficients(page_homography(params, SIZE))
    return image.transform(
        (SIZE.width, SIZE.height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=resample,
        fillcolor=0,
    )


@pytest.mark.parametrize("resample", [NEAREST, BILINEAR])
@pytest.mark.parametrize("name", sorted(PLACEMENTS))
def test_a_drawn_rectangle_lands_where_the_transformed_box_says(name, resample):
    rect = (300, 400, 520, 440)
    image = Image.new("L", (SIZE.width, SIZE.height), 0)
    ImageDraw.Draw(image).rectangle([rect[0], rect[1], rect[2] - 1, rect[3] - 1], fill=255)
    params = PLACEMENTS[name]
    ys, xs = np.nonzero(np.asarray(warp(image, params, resample)) >= 128)
    measured = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    (box,) = transform_words(page_homography(params, SIZE), [word(1, *rect)], SIZE)
    quad = np.array(box.quad).reshape(4, 2)
    expected = (quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max())
    assert max(abs(a - b) for a, b in zip(measured, expected, strict=True)) <= 1.0, (
        measured,
        expected,
    )


def scattered_words(seed, count=60):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        x0, y0 = rng.randint(100, 1350), rng.randint(100, 2150)
        out.append(word(i, x0, y0, x0 + rng.randint(40, 120), y0 + rng.randint(18, 34)))
    return out


def ink_page(words):
    gray = np.full((SIZE.height, SIZE.width), 255, dtype=np.uint8)
    for w in words:
        gray[w.y0 + 3 : w.y1 - 3, w.x0 + 3 : w.x1 - 3] = 0
    gray[1000:1002, :] = 0  # a table rule: ink outside every word box
    return gray


def warped_mask(ink, coefficients):
    image = Image.fromarray((ink * 255).astype(np.uint8))
    out = image.transform(
        (SIZE.width, SIZE.height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=NEAREST,
        fillcolor=0,
    )
    return np.asarray(out) >= 128


def test_the_ink_of_every_word_stays_inside_its_transformed_box_at_every_severity():
    for level in ("mild", "moderate", "severe"):
        for i in range(8):
            words = scattered_words(i)
            ink = word_ink_mask(ink_page(words), words)
            params = sample_page_params(CFG, level, 5, f"doc{i}", 0, (SIZE.width, SIZE.height))
            plan = plan_geometry(params, words, SIZE)
            assert plan.ok
            boxes = transform_words(plan.homography, words, SIZE)
            coverage = mask_coverage(
                warped_mask(ink, pil_coefficients(plan.homography)),
                box_mask(boxes, (SIZE.height, SIZE.width)),
            )
            assert coverage >= 0.99, (level, i, coverage)


def test_the_coverage_check_catches_a_warp_that_goes_the_wrong_way():
    words = scattered_words(1)
    ink = word_ink_mask(ink_page(words), words)
    params = PageParams(0, translation=(30.0, 25.0))
    matrix = page_homography(params, SIZE)
    boxes = box_mask(transform_words(matrix, words, SIZE), (SIZE.height, SIZE.width))
    right = mask_coverage(warped_mask(ink, pil_coefficients(matrix)), boxes)
    wrong = mask_coverage(warped_mask(ink, tuple(matrix.flatten()[:8])), boxes)
    assert right >= 0.99 and wrong < 0.2


# ---- masks ----


def test_the_word_ink_mask_keeps_only_dark_pixels_inside_word_boxes():
    gray = np.full((100, 200), 255, dtype=np.uint8)
    gray[10:20, 10:40] = 0  # inside the box
    gray[50:52, :] = 0  # a rule outside every box
    gray[12, 12] = 128  # not strictly below the threshold
    mask = word_ink_mask(gray, [word(1, 5, 5, 60, 30)])
    assert mask[10:20, 10:40].sum() == 300 - 1 and not mask[50:52, :].any() and not mask[12, 12]


def test_boxes_outside_the_array_do_not_break_the_word_ink_mask():
    gray = np.zeros((50, 50), dtype=np.uint8)
    assert word_ink_mask(gray, [word(1, -10, -10, 20, 20)]).sum() == 400


def test_the_box_mask_dilates_and_ignores_empty_boxes():
    boxes = [
        TransformedBox("a", (10, 10, 20, 20), (), 1.0, 1.0),
        TransformedBox("b", (0, 0, 0, 0), (), 1.0, 0.0),
    ]
    mask = box_mask(boxes, (40, 40), dilate=2)
    assert mask[8:22, 8:22].all() and mask.sum() == 14 * 14
    assert box_mask(boxes, (40, 40), dilate=0).sum() == 100


def test_coverage_is_the_share_of_ink_inside_the_boxes():
    ink = np.zeros((10, 10), dtype=bool)
    ink[0:2, 0:5] = True
    boxes = np.zeros((10, 10), dtype=bool)
    boxes[0:1, :] = True
    assert mask_coverage(ink, boxes) == pytest.approx(0.5)
    assert mask_coverage(np.zeros((10, 10), dtype=bool), boxes) == 1.0

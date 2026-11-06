from __future__ import annotations

import random
from dataclasses import dataclass, replace

import pytest

from auditmate.generator.geometry import (
    Geometry,
    PageSize,
    WordBox,
    check_geometry,
    group_lines,
    parse_geometry,
)

PAGE = PageSize(1654, 2340)


@dataclass(frozen=True)
class Expected:
    id: str
    page: int = 0


def box(word_id, x0, y0, x1, y1, page=0) -> WordBox:
    return WordBox(word_id, page, x0, y0, x1, y1)


def geometry(*boxes: WordBox, pages: int = 1) -> Geometry:
    return Geometry(pages=(PAGE,) * pages, words=tuple(boxes))


def codes(issues) -> list[str]:
    return sorted(i.code for i in issues)


def raw(words, pages=({"width": 794, "height": 1123},)):
    return {"pages": list(pages), "words": words}


def raw_word(word_id="w0000", x0=10.0, y0=20.0, x1=50.0, y1=40.0, page=0, **extra):
    return {
        "id": word_id,
        "page": page,
        "lines": 1,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        **extra,
    }


# ---- parse_geometry ---------------------------------------------------------------------


def test_page_size_is_the_a4_scan_size():
    assert parse_geometry(raw([])).pages == (PageSize(1654, 2340),)


def test_boxes_are_scaled_and_rounded_outward():
    word = parse_geometry(raw([raw_word(x0=10.1, y0=20.1, x1=50.1, y1=40.1)])).words[0]
    scale = 200 / 96
    assert word.x0 == int(10.1 * scale)  # floor
    assert word.y0 == int(20.1 * scale)
    assert word.x1 == int(50.1 * scale) + 1  # ceil
    assert word.y1 == int(40.1 * scale) + 1


def test_exact_pixel_values_are_not_pushed_outward_by_float_noise():
    word = parse_geometry(raw([raw_word(x0=48, y0=96, x1=96, y1=144)])).words[0]
    assert word.bbox == [100, 200, 200, 300]


@pytest.mark.parametrize("css", [60, 108, 120])
def test_float_noise_above_a_whole_pixel_does_not_widen_the_box(css):
    # css * (200 / 96) evaluates to e.g. 125.00000000000001 for css = 60
    word = parse_geometry(raw([raw_word(x0=0, y0=0, x1=css, y1=css)])).words[0]
    assert word.x1 == round(css * 200 / 96)


def test_the_line_count_is_kept_and_defaults_to_one_on_a_plain_box():
    assert parse_geometry(raw([raw_word(lines=2)])).words[0].lines == 2
    assert WordBox("w", 0, 1, 1, 5, 5).lines == 1


def test_block_and_page_are_kept():
    word = parse_geometry(
        raw([raw_word(page=1, block="table")], pages=[{"width": 794, "height": 1123}] * 2)
    ).words[0]
    assert (word.page, word.block) == (1, "table")


@pytest.mark.parametrize(
    "report",
    [
        {"words": []},
        {"pages": [], "words": []},
        {"pages": [{"width": 794}], "words": []},
        raw([{"id": "w0", "page": 0, "x0": 1, "y0": 1, "x1": 2}]),
        raw([raw_word(x0="left")]),
        raw([{"id": "w0", "page": 0, "x0": 1, "y0": 1, "x1": 2, "y1": 2}]),  # no line count
        raw([raw_word(lines="two")]),
    ],
)
def test_a_malformed_report_is_rejected(report):
    with pytest.raises(ValueError, match="malformed geometry report"):
        parse_geometry(report)


def test_words_on_one_row_share_a_line_and_rows_are_numbered_top_to_bottom():
    words = [
        box("c", 10, 200, 60, 230),
        box("a", 10, 100, 60, 130),
        box("b", 80, 102, 140, 131),
    ]
    assert group_lines(words) == {"a": 1, "b": 1, "c": 2}


def test_a_taller_word_does_not_merge_the_next_row_into_its_line():
    words = [
        box("tall", 10, 100, 60, 160),
        box("short", 80, 110, 140, 135),  # same row, inside the tall word
        box("next", 10, 150, 60, 180),  # next row, overlaps only the tall word's tail
    ]
    lines = group_lines(words)
    assert lines["tall"] == lines["short"]
    assert lines["next"] != lines["tall"]


def test_a_tall_word_stays_with_its_short_neighbour_although_their_centres_differ():
    words = [box("tall", 10, 100, 60, 150), box("short", 80, 100, 140, 120)]
    lines = group_lines(words)
    assert lines["tall"] == lines["short"]


def test_touching_rows_are_separate_lines():
    words = [box("a", 10, 100, 60, 130), box("b", 10, 130, 60, 160)]
    lines = group_lines(words)
    assert lines["a"] != lines["b"]


def test_line_numbers_continue_across_pages():
    words = [box("p1", 10, 10, 60, 40, page=1), box("p0", 10, 10, 60, 40, page=0)]
    assert group_lines(words) == {"p0": 1, "p1": 2}


def test_a_light_vertical_overlap_does_not_put_words_on_one_line():
    words = [box("a", 10, 100, 60, 130), box("b", 80, 121, 140, 151)]  # 30% of the height
    lines = group_lines(words)
    assert lines["a"] != lines["b"]


def test_the_shortest_word_of_a_line_is_its_reference_not_the_first_word():
    words = [
        box("tall", 10, 100, 60, 175),  # visited first: its centre is the highest
        box("short", 80, 140, 140, 160),
        box("next", 10, 161, 60, 181),  # overlaps the tall word's tail, not the short word
    ]
    lines = group_lines(words)
    assert lines["tall"] == lines["short"]
    assert lines["next"] != lines["tall"]


def test_the_result_does_not_depend_on_input_order():
    words = [
        box(f"w{i}", 10 + 90 * (i % 4), 100 + 40 * (i // 4), 80 + 90 * (i % 4), 130 + 40 * (i // 4))
        for i in range(12)
    ]
    expected = group_lines(words)
    for seed in range(5):
        shuffled = words[:]
        random.Random(seed).shuffle(shuffled)
        assert group_lines(shuffled) == expected


def test_no_words_gives_no_lines():
    assert group_lines([]) == {}


# ---- check_geometry ---------------------------------------------------------------------


def test_clean_geometry_has_no_issues():
    boxes = [box("w0", 10, 10, 60, 40), box("w1", 70, 10, 120, 40)]
    assert (
        check_geometry([Expected("w0"), Expected("w1")], geometry(*boxes), expected_pages=1) == []
    )


def test_missing_and_extra_words_are_reported():
    issues = check_geometry(
        [Expected("w0"), Expected("w1")], geometry(box("w0", 1, 1, 9, 9), box("w9", 20, 1, 29, 9))
    )
    assert codes(issues) == ["EXTRA_WORD", "MISSING_WORD"]
    assert {i.path for i in issues} == {"w1", "w9"}


def test_a_word_measured_twice_is_reported():
    boxes = [box("w0", 1, 1, 9, 9), box("w0", 20, 1, 29, 9)]
    assert "DUPLICATE_WORD" in codes(check_geometry([Expected("w0")], geometry(*boxes)))


@pytest.mark.parametrize(
    "bad", [box("w0", 5, 5, 5, 20), box("w0", 5, 5, 20, 5), box("w0", 20, 5, 5, 20)]
)
def test_empty_or_inverted_boxes_are_reported(bad):
    assert codes(check_geometry([Expected("w0")], geometry(bad))) == ["EMPTY_BOX"]


@pytest.mark.parametrize(
    "bad",
    [
        box("w0", -1, 10, 50, 40),
        box("w0", 10, -1, 50, 40),
        box("w0", 10, 10, 1655, 40),
        box("w0", 10, 10, 50, 2341),
    ],
)
def test_overflow_on_every_side_is_reported(bad):
    assert codes(check_geometry([Expected("w0")], geometry(bad))) == ["OVERFLOW"]


def test_a_box_touching_the_page_edge_is_not_overflow():
    assert check_geometry([Expected("w0")], geometry(box("w0", 0, 0, 1654, 2340))) == []


def test_a_word_on_the_wrong_page_is_reported():
    issues = check_geometry(
        [Expected("w0", page=0)], geometry(box("w0", 1, 1, 9, 9, page=1), pages=2)
    )
    assert codes(issues) == ["PAGE_MISMATCH"]


def test_a_word_on_an_unrendered_page_is_reported_not_crashed():
    issues = check_geometry([Expected("w0", page=3)], geometry(box("w0", 1, 1, 9, 9, page=3)))
    assert codes(issues) == ["PAGE_MISMATCH"]


def test_page_count_is_checked_when_given():
    assert codes(check_geometry([], geometry(pages=2), expected_pages=1)) == ["PAGE_COUNT"]
    assert check_geometry([], geometry(pages=2)) == []


def test_overlap_above_a_quarter_of_the_smaller_box_is_reported():
    a, b = box("a", 0, 0, 100, 100), box("b", 70, 0, 170, 100)  # 30% of either box
    assert codes(check_geometry([Expected("a"), Expected("b")], geometry(a, b))) == ["OVERLAP"]


def test_overlap_of_exactly_a_quarter_is_within_the_limit():
    a, b = box("a", 0, 0, 100, 100), box("b", 75, 0, 175, 100)
    assert check_geometry([Expected("a"), Expected("b")], geometry(a, b)) == []


def test_a_small_box_inside_a_large_one_is_judged_against_the_smaller_box():
    a, b = box("a", 0, 0, 200, 100), box("b", 10, 10, 30, 30)
    assert codes(check_geometry([Expected("a"), Expected("b")], geometry(a, b))) == ["OVERLAP"]


def test_touching_boxes_do_not_overlap():
    a, b = box("a", 0, 0, 100, 40), box("b", 100, 0, 200, 40)
    assert check_geometry([Expected("a"), Expected("b")], geometry(a, b)) == []


def test_boxes_on_different_pages_never_overlap():
    a, b = box("a", 0, 0, 100, 40, page=0), box("b", 0, 0, 100, 40, page=1)
    assert check_geometry([Expected("a"), Expected("b", 1)], geometry(a, b, pages=2)) == []


def test_overlap_is_found_between_non_adjacent_boxes_in_x_order():
    wide = box("wide", 0, 0, 500, 40)
    small = [box(f"s{i}", 100 * i + 5, 100, 100 * i + 50, 140) for i in range(4)]
    inside = box("inside", 410, 5, 460, 35)
    boxes = [wide, *small, inside]
    issues = check_geometry([Expected(b.id) for b in boxes], geometry(*boxes))
    assert [i.path for i in issues] == ["wide,inside"]


def test_a_word_that_wrapped_onto_two_lines_is_reported_even_when_nothing_overlaps_it():
    wrapped = replace(box("w0", 10, 10, 200, 110), lines=2)
    issues = check_geometry([Expected("w0")], geometry(wrapped))
    assert codes(issues) == ["WRAPPED_WORD"]
    assert issues[0].path == "w0" and issues[0].message == "2 lines"


@pytest.mark.parametrize("lines", [0, 1])
def test_a_word_on_a_single_line_is_not_reported_as_wrapped(lines):
    assert (
        check_geometry([Expected("w0")], geometry(replace(box("w0", 10, 10, 60, 40), lines=lines)))
        == []
    )


def test_a_wrapped_word_does_not_hide_other_defects_of_the_same_word():
    bad = replace(box("w0", -5, 10, 60, 40), lines=3)
    assert codes(check_geometry([Expected("w0")], geometry(bad))) == ["OVERFLOW", "WRAPPED_WORD"]

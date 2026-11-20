from __future__ import annotations

import json
from pathlib import Path

import pytest

from auditmate.generator import build
from auditmate.generator.build import (
    console_safe,
    format_report,
    main,
    missing_fonts,
    parse_args,
    resolve_ie_dir,
)
from auditmate.generator.dataset import AcceptedTransaction, BuildReport, Rejection
from auditmate.generator.render import RenderError
from auditmate.validator import Issue

DEV_FAMILIES = ("NotoNaskhArabic", "NotoSansArabic", "Amiri")
HELD_OUT_FAMILIES = ("Cairo", "NotoSansArabic")


class Session:
    """Context-manager wrapper with the surface of ``render.Renderer``."""

    def __init__(self, renderer, version: str = "Chromium 999") -> None:
        self.renderer, self.browser_version = renderer, version
        self.entered = self.exited = 0

    def __enter__(self) -> Session:
        self.entered += 1
        return self

    def __exit__(self, *exc_info) -> None:
        self.exited += 1

    def render(self, plan, out_dir):
        return self.renderer.render(plan, out_dir)


def make_fonts(root: Path, families=DEV_FAMILIES) -> Path:
    for family in families:
        (root / family).mkdir(parents=True, exist_ok=True)
        for style in ("Regular", "Bold"):
            (root / family / f"{family}-{style}.ttf").write_bytes(family.encode() + style.encode())
    return root


@pytest.fixture
def pools_loader(monkeypatch, make_pools):
    seen = []

    def load(split, ie_dir=None):
        seen.append((split, ie_dir))
        return make_pools(split)

    monkeypatch.setattr(build, "load_pools", load)
    return seen


def argv(tmp_path: Path, *extra: str, fonts: Path | None = None) -> list[str]:
    fonts = fonts or make_fonts(tmp_path / "fonts")
    return [
        "--out",
        str(tmp_path / "out"),
        "--fonts",
        str(fonts),
        "--ie-dir",
        str(tmp_path / "ie"),
        *extra,
    ]


# ---- arguments ----


def test_the_defaults_match_the_documented_command():
    args = parse_args([])
    assert args.long_share == 0.15
    assert (args.split, args.count, args.seed, args.start_index) == ("dev", 20, 2026, 0)
    assert args.out == Path("data/dataset") and args.fonts == Path("assets/fonts")
    assert args.ie_dir == Path("data/pools") and args.allow_rejections is False


def test_every_option_can_be_set():
    args = parse_args(
        [
            "--split",
            "heldout",
            "--long-share",
            "0.4",
            "--count",
            "5",
            "--seed",
            "9",
            "--start-index",
            "3",
            "--out",
            "o",
            "--fonts",
            "f",
            "--ie-dir",
            "i",
            "--allow-rejections",
        ]
    )
    assert args.long_share == 0.4
    assert (args.split, args.count, args.seed, args.start_index) == ("heldout", 5, 9, 3)
    assert (args.out, args.fonts, args.ie_dir) == (Path("o"), Path("f"), Path("i"))
    assert args.allow_rejections is True


@pytest.mark.parametrize(
    "bad",
    [
        ["--split", "test"],
        ["--long-share", "1.5"],
        ["--long-share", "-0.1"],
        ["--long-share", "x"],
        ["--count", "0"],
        ["--count", "x"],
        ["--start-index", "-1"],
    ],
)
def test_invalid_arguments_exit_with_status_2(bad):
    with pytest.raises(SystemExit) as stop:
        parse_args(bad)
    assert stop.value.code == 2


def test_the_ie_folder_is_used_only_when_it_holds_the_splits_file(tmp_path):
    assert resolve_ie_dir(tmp_path, "dev") is None
    (tmp_path / "ie_dev.json").write_text("{}", encoding="utf-8")
    assert resolve_ie_dir(tmp_path, "dev") == tmp_path
    assert resolve_ie_dir(tmp_path, "heldout") is None
    assert resolve_ie_dir(None, "dev") is None
    assert resolve_ie_dir(tmp_path / "missing", "dev") is None


# ---- fonts ----


def test_no_font_is_missing_when_every_template_font_is_present(tmp_path):
    assert missing_fonts(make_fonts(tmp_path), "dev") == []
    assert missing_fonts(make_fonts(tmp_path, HELD_OUT_FAMILIES), "heldout") == []


def test_missing_fonts_are_listed_per_file_and_per_split(tmp_path):
    make_fonts(tmp_path, DEV_FAMILIES)
    assert [p.name for p in missing_fonts(tmp_path, "heldout")] == [
        "Cairo-Regular.ttf",
        "Cairo-Bold.ttf",
    ]
    (tmp_path / "Amiri" / "Amiri-Bold.ttf").unlink()
    assert [p.name for p in missing_fonts(tmp_path, "dev")] == ["Amiri-Bold.ttf"]


def test_a_missing_fonts_folder_lists_every_needed_file(tmp_path):
    assert len(missing_fonts(tmp_path / "nowhere", "dev")) == 2 * len(DEV_FAMILIES)


# ---- running ----


def test_a_successful_run_returns_zero_and_prints_a_summary(
    tmp_path, make_renderer, pools_loader, capsys
):
    session = Session(make_renderer())
    assert main(argv(tmp_path, "--count", "6"), renderer_factory=lambda: session) == 0
    output = capsys.readouterr().out
    assert "split dev: 6 of 6 transactions accepted" in output
    assert "subsets: " in output and "REJECTED" not in output
    assert f"output: {tmp_path / 'out'}" in output
    assert (tmp_path / "out" / "splits.json").exists()
    assert (session.entered, session.exited) == (1, 1)


def test_the_browser_version_the_seed_and_the_range_reach_the_dataset(
    tmp_path, make_renderer, pools_loader
):
    session = Session(make_renderer(), version="Chromium 156.0.1")
    code = main(
        argv(tmp_path, "--count", "3", "--start-index", "4", "--seed", "11"),
        renderer_factory=lambda: session,
    )
    record = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))["runs"][
        "dev"
    ]
    assert code == 0
    assert record["browser_version"] == "Chromium 156.0.1"
    assert (record["config"]["master_seed"], record["start_index"], record["requested"]) == (
        11,
        4,
        3,
    )


def test_the_held_out_split_is_built_with_the_held_out_fonts(
    tmp_path, make_renderer, pools_loader, capsys
):
    fonts = make_fonts(tmp_path / "fonts", HELD_OUT_FAMILIES)
    code = main(argv(tmp_path, "--split", "heldout", "--count", "4", fonts=fonts),
                renderer_factory=lambda: Session(make_renderer()))  # fmt: skip
    assert code == 0
    assert pools_loader == [("heldout", None)]
    assert "subsets: test_unseen=4" in capsys.readouterr().out


def test_the_ie_folder_is_passed_to_the_pools_only_when_it_exists(
    tmp_path, make_renderer, pools_loader, capsys
):
    main(argv(tmp_path, "--count", "1"), renderer_factory=lambda: Session(make_renderer()))
    assert pools_loader[-1] == ("dev", None)
    assert "no ie_dev.json" in capsys.readouterr().out
    (tmp_path / "ie").mkdir()
    (tmp_path / "ie" / "ie_dev.json").write_text("{}", encoding="utf-8")
    main(argv(tmp_path, "--count", "1"), renderer_factory=lambda: Session(make_renderer()))
    assert pools_loader[-1] == ("dev", tmp_path / "ie")
    assert "no ie_dev.json" not in capsys.readouterr().out


def test_rejections_make_the_exit_status_one_unless_allowed(
    tmp_path, make_renderer, pools_loader, capsys
):
    def failing():
        return Session(
            make_renderer(
                fail=lambda plan: (
                    RenderError("font face failed") if "d000001" in plan.doc_id else None
                )
            )
        )

    assert main(argv(tmp_path, "--count", "3"), renderer_factory=failing) == 1
    output = capsys.readouterr().out
    assert "2 of 3 transactions accepted" in output
    assert "REJECTED txn_d000001 at gate render" in output
    assert "RenderError: font face failed" in output
    assert main(argv(tmp_path, "--count", "3", "--allow-rejections"), renderer_factory=failing) == 0


def test_separation_issues_fail_the_run_even_when_rejections_are_allowed(
    tmp_path, make_renderer, pools_loader, monkeypatch, capsys
):
    report = BuildReport("dev", (), (), (Issue("HELD_OUT_TEMPLATE", "doc_1", "in train"),))
    monkeypatch.setattr(build, "build_dataset", lambda *a, **k: report)
    code = main(
        argv(tmp_path, "--allow-rejections"), renderer_factory=lambda: Session(make_renderer())
    )
    assert code == 1
    assert "SEPARATION HELD_OUT_TEMPLATE doc_1 in train" in capsys.readouterr().out


def test_missing_fonts_stop_the_run_before_anything_starts(
    tmp_path, make_renderer, pools_loader, capsys
):
    started = []
    code = main(
        [
            "--out",
            str(tmp_path / "out"),
            "--fonts",
            str(tmp_path / "none"),
            "--ie-dir",
            str(tmp_path),
        ],
        renderer_factory=lambda: started.append(1) or Session(make_renderer()),
    )
    assert code == 2 and started == [] and pools_loader == []
    assert not (tmp_path / "out").exists()
    assert "missing font files" in capsys.readouterr().out


def test_the_browser_is_closed_even_when_the_build_fails(
    tmp_path, make_renderer, pools_loader, monkeypatch
):
    def explode(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(build, "build_dataset", explode)
    session = Session(make_renderer())
    with pytest.raises(RuntimeError, match="disk full"):
        main(argv(tmp_path), renderer_factory=lambda: session)
    assert (session.entered, session.exited) == (1, 1)


# ---- console output ----


def test_console_text_is_ascii_only():
    assert console_safe("خط") == "\\u062e\\u0637"
    assert console_safe("plain 123") == "plain 123"


def test_arabic_in_a_rejection_never_reaches_the_console_as_non_ascii(
    tmp_path, make_renderer, pools_loader, capsys
):
    factory = lambda: Session(make_renderer(fail=lambda plan: RenderError("خط غير محمل")))  # noqa: E731
    assert main(argv(tmp_path, "--count", "1"), renderer_factory=factory) == 1
    output = capsys.readouterr().out
    assert output.isascii() and "\\u062e" in output


def test_format_report_for_an_empty_run():
    lines = format_report(BuildReport("heldout", (), (), ()), Path("o"))
    assert lines == ["split heldout: 0 of 0 transactions accepted", "output: o"]


def test_format_report_counts_subsets_and_lists_rejections_in_order():
    accepted = tuple(
        AcceptedTransaction(f"t{i}", s, ()) for i, s in enumerate(["train", "train", "validation"])
    )
    rejected = (Rejection("t9", "geometry", ("a", "b")),)
    lines = format_report(BuildReport("dev", accepted, rejected, ()), Path("o"))
    assert lines[:2] == [
        "split dev: 3 of 4 transactions accepted",
        "subsets: train=2, validation=1",
    ]
    assert lines[2:5] == ["REJECTED t9 at gate geometry", "    a", "    b"]


def test_separation_issues_with_arabic_text_are_printed_as_ascii(
    tmp_path, make_renderer, pools_loader, monkeypatch, capsys
):
    issue = Issue("HELD_OUT_POOL", "مستند_1", "في التدريب")
    monkeypatch.setattr(
        build, "build_dataset", lambda *a, **k: BuildReport("dev", (), (), (issue,))
    )
    assert main(argv(tmp_path), renderer_factory=lambda: Session(make_renderer())) == 1
    output = capsys.readouterr().out
    assert output.isascii() and "\\u0645" in output


@pytest.mark.parametrize(
    ("extra", "expected"),
    [([], 0.15), (["--long-share", "0.3"], 0.3), (["--long-share", "0"], 0.0)],
)
def test_the_long_document_share_reaches_the_sampler_and_the_manifest(
    tmp_path, make_renderer, pools_loader, extra, expected
):
    code = main(
        argv(tmp_path, "--count", "2", *extra), renderer_factory=lambda: Session(make_renderer())
    )
    record = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))["runs"][
        "dev"
    ]
    assert code == 0
    assert record["config"]["long_document_probability"] == expected

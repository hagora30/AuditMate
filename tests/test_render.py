from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from auditmate.generator import render
from auditmate.generator.render import (
    RenderError,
    check_fonts,
    png_size,
    render_with_page,
)

OK_FONTS = [
    {"family": "DocFont", "weight": "400", "status": "loaded"},
    {"family": "DocFont", "weight": "700", "status": "unloaded"},
]


def png_header(width: int, height: int) -> bytes:
    """Signature and IHDR only: enough for png_size, not a decodable image."""
    ihdr = struct.pack(">II", width, height) + bytes([8, 0, 0, 0, 0])
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr


def report(pages: int = 1, words=None) -> dict:
    words = words if words is not None else [("w0000", 0), ("w0001", 0)]
    return {
        "pages": [{"width": 794, "height": 1123}] * pages,
        "words": [
            {
                "id": word_id,
                "page": page,
                "block": "header",
                "lines": 1,
                "x0": 10.0 + 60 * i,
                "y0": 20.0,
                "x1": 60.0 + 60 * i,
                "y1": 40.0,
            }
            for i, (word_id, page) in enumerate(words)
        ],
    }


class FakeElement:
    def __init__(self, calls: list, size: tuple[int, int]) -> None:
        self.calls, self.size = calls, size

    def screenshot(self, *, path: str, type: str = "png") -> None:
        self.calls.append(("screenshot", Path(path).name))
        Path(path).write_bytes(png_header(*self.size))


@dataclass
class FakePage:
    measured: dict = field(default_factory=report)
    fonts: list = field(default_factory=lambda: list(OK_FONTS))
    sizes: list = field(default_factory=lambda: [(1654, 2340)])
    calls: list = field(default_factory=list)
    pdf_kwargs: dict = field(default_factory=dict)

    def goto(self, url: str, **kwargs) -> None:
        self.calls.append(("goto", url, kwargs))

    def emulate_media(self, **kwargs) -> None:
        self.calls.append(("emulate_media", kwargs))

    def evaluate(self, script: str):
        if script == render._READY_JS:
            self.calls.append(("fonts_ready",))
            return True
        if script == render._FONTS_JS:
            self.calls.append(("fonts",))
            return self.fonts
        assert script == render._MEASURE_JS
        self.calls.append(("measure",))
        return self.measured

    def query_selector_all(self, selector: str) -> list:
        self.calls.append(("query", selector))
        return [FakeElement(self.calls, size) for size in self.sizes]

    def pdf(self, **kwargs) -> None:
        self.calls.append(("pdf",))
        self.pdf_kwargs = kwargs
        Path(kwargs["path"]).write_bytes(b"%PDF-1.7")

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]


@dataclass(frozen=True)
class FakeWord:
    id: str
    page: int = 0


@dataclass(frozen=True)
class FakePlan:
    doc_id: str = "inv_000001"
    html: str = "<!doctype html><p>فاتورة INV-1</p>"
    pages: int = 1
    words: tuple = (FakeWord("w0000"), FakeWord("w0001"))


# ---- render_with_page ---------------------------------------------------------------------


def test_the_html_is_written_as_utf8_and_loaded_from_a_file_uri(tmp_path):
    page = FakePage()
    result = render_with_page(page, FakePlan(), tmp_path)
    assert result.html_path == tmp_path / "html" / "inv_000001.html"
    assert result.html_path.read_text(encoding="utf-8") == FakePlan().html
    goto = page.calls[0]
    assert goto[0] == "goto"
    assert goto[1] == result.html_path.resolve().as_uri()
    assert goto[1].startswith("file://")


def test_the_steps_run_in_order_and_the_pdf_comes_last(tmp_path):
    page = FakePage()
    render_with_page(page, FakePlan(), tmp_path)
    assert page.names() == [
        "goto",
        "emulate_media",
        "fonts_ready",
        "fonts",
        "measure",
        "query",
        "screenshot",
        "pdf",
    ]
    assert page.calls[1][1] == {"media": "print"}
    assert ("query", ".page") in page.calls


def test_the_pdf_uses_the_css_page_size(tmp_path):
    page = FakePage()
    result = render_with_page(page, FakePlan(), tmp_path)
    assert page.pdf_kwargs["prefer_css_page_size"] is True
    assert page.pdf_kwargs["print_background"] is True
    assert result.pdf_path == tmp_path / "pdf" / "inv_000001.pdf"
    assert result.pdf_path.read_bytes().startswith(b"%PDF")


def test_the_measured_geometry_is_returned_in_output_pixels(tmp_path):
    result = render_with_page(FakePage(), FakePlan(), tmp_path)
    assert result.geometry.pages[0].width == 1654
    assert result.geometry.pages[0].height == 2340
    first = result.geometry.words[0]
    assert (first.id, first.page, first.block) == ("w0000", 0, "header")
    # 10 -> 20.83 floors to 20; 60 -> 125.0 stays; 20 -> 41.67 floors to 41; 40 -> 83.33 ceils to 84
    assert first.bbox == [20, 41, 125, 84]


def test_one_image_per_page_named_after_the_document(tmp_path):
    page = FakePage(
        measured=report(pages=2, words=[("w0000", 0), ("w0001", 1)]),
        sizes=[(1654, 2340), (1654, 2340)],
    )
    result = render_with_page(page, FakePlan(pages=2), tmp_path)
    assert [p.name for p in result.image_paths] == ["inv_000001_p0.png", "inv_000001_p1.png"]
    assert all(p.parent == tmp_path / "images" and p.exists() for p in result.image_paths)


@pytest.mark.parametrize("status", ["error"])
def test_a_failed_font_aborts_before_anything_is_measured(tmp_path, status):
    page = FakePage(fonts=[{"family": "DocFont", "weight": "400", "status": status}])
    with pytest.raises(RenderError, match="failed to load"):
        render_with_page(page, FakePlan(), tmp_path)
    assert "measure" not in page.names() and "screenshot" not in page.names()
    assert "pdf" not in page.names()


def test_no_loaded_font_aborts(tmp_path):
    page = FakePage(fonts=[{"family": "DocFont", "weight": "400", "status": "unloaded"}])
    with pytest.raises(RenderError, match="no font face loaded"):
        render_with_page(page, FakePlan(), tmp_path)
    assert "measure" not in page.names()


def test_a_malformed_measurement_is_rejected_and_nothing_is_screenshotted(tmp_path):
    page = FakePage(measured={"pages": [], "words": []})
    with pytest.raises(ValueError, match="malformed geometry report"):
        render_with_page(page, FakePlan(), tmp_path)
    assert "screenshot" not in page.names()


def test_a_document_without_page_elements_is_rejected(tmp_path):
    page = FakePage(sizes=[])
    with pytest.raises(RenderError, match="0 page elements, 1 measured"):
        render_with_page(page, FakePlan(), tmp_path)
    assert "pdf" not in page.names()


@pytest.mark.parametrize("size", [(1654, 2340), (1655, 2341), (1653, 2339)])
def test_an_image_within_one_pixel_of_the_page_is_accepted(tmp_path, size):
    render_with_page(FakePage(sizes=[size]), FakePlan(), tmp_path)


@pytest.mark.parametrize("size", [(1656, 2340), (1654, 2342), (794, 1123), (1654, 2338)])
def test_an_image_of_the_wrong_size_is_rejected(tmp_path, size):
    page = FakePage(sizes=[size])
    with pytest.raises(RenderError, match="expected 1654x2340"):
        render_with_page(page, FakePlan(), tmp_path)
    assert "pdf" not in page.names()


def test_the_output_folders_are_created(tmp_path):
    out = tmp_path / "deep" / "out"
    render_with_page(FakePage(), FakePlan(), out)
    assert {p.name for p in out.iterdir()} == {"html", "images", "pdf"}


# ---- check_fonts and png_size -------------------------------------------------------------


def test_check_fonts_accepts_loaded_and_unused_faces():
    check_fonts(OK_FONTS)


@pytest.mark.parametrize(
    ("faces", "message"),
    [
        ([], "no font face loaded"),
        ([{"family": "A", "weight": "400", "status": "loading"}], "no font face loaded"),
        (
            [
                {"family": "A", "weight": "400", "status": "loaded"},
                {"family": "A", "weight": "700", "status": "error"},
            ],
            "A 700",
        ),
    ],
)
def test_check_fonts_rejects_failures(faces, message):
    with pytest.raises(RenderError, match=message):
        check_fonts(faces)


def test_png_size_reads_the_header(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(png_header(1654, 2340))
    assert png_size(path) == (1654, 2340)


def test_png_size_checks_the_signature_and_the_header_chunk_separately(tmp_path):
    good = png_header(10, 20)
    bad_signature = b"\x89PNX\r\n\x1a\n" + good[8:]
    bad_chunk = good[:12] + b"IDAT" + good[16:]
    for name, content in (("sig.png", bad_signature), ("chunk.png", bad_chunk)):
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(RenderError, match="not a PNG"):
            png_size(path)


@pytest.mark.parametrize(
    "content", [b"", b"not a png at all, just text bytes", b"\x89PNG\r\n\x1a\n"]
)
def test_png_size_rejects_other_files(tmp_path, content):
    path = tmp_path / "a.png"
    path.write_bytes(content)
    with pytest.raises(RenderError, match="not a PNG"):
        png_size(path)


# ---- the measuring script -----------------------------------------------------------------


def test_the_measuring_script_reports_every_key_that_parse_geometry_reads():
    for key in (
        "pages",
        "words",
        "id",
        "page",
        "block",
        "lines",
        "x0",
        "y0",
        "x1",
        "y1",
        "width",
        "height",
    ):
        assert key in render._MEASURE_JS
    assert "getBoundingClientRect" in render._MEASURE_JS
    assert "getClientRects" in render._MEASURE_JS
    assert "'.w'" in render._MEASURE_JS and "'.page'" in render._MEASURE_JS


def test_the_line_count_of_each_word_is_passed_through_to_the_geometry(tmp_path):
    measured = report()
    measured["words"][1]["lines"] = 2
    result = render_with_page(FakePage(measured=measured), FakePlan(), tmp_path)
    assert [w.lines for w in result.geometry.words] == [1, 2]


def test_a_report_from_a_script_without_line_counts_is_rejected(tmp_path):
    measured = report()
    for word in measured["words"]:
        del word["lines"]
    with pytest.raises(ValueError, match="malformed geometry report"):
        render_with_page(FakePage(measured=measured), FakePlan(), tmp_path)

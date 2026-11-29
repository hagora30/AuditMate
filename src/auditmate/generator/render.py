from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from auditmate.generator.geometry import SCALE, Geometry, parse_geometry

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from auditmate.generator.html_render import RenderPlan

IMAGE_TOLERANCE = 1  # px; Chromium may round an element screenshot by one pixel
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_READY_JS = "document.fonts.ready.then(() => true)"
_FONTS_JS = "[...document.fonts].map(f => ({family: f.family, weight: f.weight, status: f.status}))"
_MEASURE_JS = """() => {
  const report = {pages: [], words: []};
  document.querySelectorAll('.page').forEach((page, index) => {
    const frame = page.getBoundingClientRect();
    report.pages.push({width: frame.width, height: frame.height});
    page.querySelectorAll('.w').forEach(span => {
      const box = span.getBoundingClientRect();
      const block = span.closest('[data-block]');
      let lines = 0;
      let bottom = -Infinity;
      [...span.getClientRects()]
        .filter(rect => rect.width > 0 && rect.height > 0)
        .sort((a, b) => a.top - b.top)
        .forEach(rect => {
          if (lines === 0 || rect.top + rect.height / 2 >= bottom) lines += 1;
          bottom = Math.max(bottom, rect.bottom);
        });
      report.words.push({
        id: span.dataset.id,
        page: index,
        block: block ? block.dataset.block : null,
        lines: lines,
        x0: box.left - frame.left,
        y0: box.top - frame.top,
        x1: box.right - frame.left,
        y1: box.bottom - frame.top,
      });
    });
  });
  return report;
}"""


class RenderError(RuntimeError):
    """The browser run cannot be trusted; the document must be rejected."""


@dataclass(frozen=True)
class RenderResult:
    geometry: Geometry
    html_path: Path
    image_paths: tuple[Path, ...]
    pdf_path: Path


def check_fonts(faces: Sequence[Mapping[str, Any]]) -> None:
    """Abort when a font face failed to load or when no face loaded at all.

    Faces that are declared but never used stay ``unloaded``, which is fine. A page drawn
    with a fallback font would produce wrong boxes without any other sign.
    """
    failed = [f"{f.get('family')} {f.get('weight')}" for f in faces if f.get("status") == "error"]
    if failed:
        raise RenderError(f"font face failed to load: {', '.join(failed)}")
    if not any(f.get("status") == "loaded" for f in faces):
        raise RenderError("no font face loaded")


def png_size(path: Path) -> tuple[int, int]:
    """Width and height of a PNG, read from its header."""
    header = Path(path).read_bytes()[:24]
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise RenderError(f"not a PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def render_with_page(page: Any, plan: RenderPlan, out_dir: Path) -> RenderResult:
    """Draw ``plan`` on ``page``; write ``html/``, ``images/`` and ``pdf/`` under ``out_dir``.

    Page methods used: ``goto``, ``emulate_media``, ``evaluate``, ``query_selector_all``
    (elements with ``screenshot``) and ``pdf``.
    """
    root = Path(out_dir)
    html_path = root / "html" / f"{plan.doc_id}.html"
    pdf_path = root / "pdf" / f"{plan.doc_id}.pdf"
    for folder in (html_path.parent, pdf_path.parent, root / "images"):
        folder.mkdir(parents=True, exist_ok=True)
    html_path.write_text(plan.html, encoding="utf-8")

    page.goto(html_path.resolve().as_uri(), wait_until="load")
    page.emulate_media(media="print")
    page.evaluate(_READY_JS)
    check_fonts(page.evaluate(_FONTS_JS))

    geometry = parse_geometry(page.evaluate(_MEASURE_JS))
    elements = page.query_selector_all(".page")
    if len(elements) != len(geometry.pages):
        raise RenderError(f"{len(elements)} page elements, {len(geometry.pages)} measured")

    image_paths: list[Path] = []
    for index, (element, size) in enumerate(zip(elements, geometry.pages, strict=True)):
        image = root / "images" / f"{plan.doc_id}_p{index}.png"
        element.screenshot(path=str(image), type="png")
        width, height = png_size(image)
        if abs(width - size.width) > IMAGE_TOLERANCE or abs(height - size.height) > IMAGE_TOLERANCE:
            raise RenderError(
                f"page {index} image is {width}x{height}, expected {size.width}x{size.height}"
            )
        image_paths.append(image)

    page.pdf(path=str(pdf_path), prefer_css_page_size=True, print_background=True)
    return RenderResult(geometry, html_path, tuple(image_paths), pdf_path)


def _page_css_size() -> tuple[int, int]:
    from auditmate.generator.html_render import PAGE_HEIGHT, PAGE_WIDTH

    return PAGE_WIDTH, PAGE_HEIGHT


def _start_playwright() -> Any:
    from playwright.sync_api import sync_playwright

    return sync_playwright().start()


class Renderer:
    """Owns one headless Chromium page and renders plans on it. Use as a context manager."""

    def __init__(self, *, headless: bool = True) -> None:
        self._headless = headless
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None

    def __enter__(self) -> Renderer:
        width, height = _page_css_size()
        self._playwright = _start_playwright()
        try:
            self._browser = self._playwright.chromium.launch(headless=self._headless)
            context = self._browser.new_context(
                viewport={"width": width, "height": height}, device_scale_factor=SCALE
            )
            self._page = context.new_page()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        finally:
            if self._playwright is not None:
                self._playwright.stop()
            self._playwright = self._browser = self._page = None

    @property
    def browser_version(self) -> str:
        if self._browser is None:
            raise RuntimeError("renderer is not started")
        return str(self._browser.version)

    def render(self, plan: RenderPlan, out_dir: Path) -> RenderResult:
        if self._page is None:
            raise RuntimeError("renderer is not started")
        return render_with_page(self._page, plan, out_dir)

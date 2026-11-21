from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from auditmate.generator.geometry import Geometry, PageSize, WordBox
from auditmate.generator.pools import (
    BuyerType,
    District,
    LegalForm,
    Pools,
    Product,
    Sector,
    Street,
    Unit,
    Word,
)
from auditmate.generator.render import RenderResult

PAGE = PageSize(800, 1123)  # low-resolution A4 surrogate for fast fake-browser integration tests


def toy_pools(split: str = "dev", tag: str = "a") -> Pools:
    units = {"piece": Unit("piece", "قطعة", "pcs", True)}
    products = tuple(
        Product(
            f"P{i:02d}",
            "office",
            f"صنف {i}",
            f"Item {i}",
            "piece",
            (Decimal("10"), Decimal("200")),
            ("A", "B"),
        )
        for i in range(12)
    )
    return Pools(
        split=split,  # type: ignore[arg-type]
        version=f"toy-{tag}",
        legal_forms=(LegalForm("شركة", "Co."),),
        sectors=(Sector("general", "للتوريدات", "Supplies", ("all",)),),
        vendor_brands=(Word("النيل", "Nile"), Word("الهرم", "Pyramid")),
        buyer_brands=(Word("الأمل", "Hope"), Word("السلام", "Peace")),
        buyer_types=(BuyerType("co", "شركة {b}", "{b} Company"),),
        districts=(District("المعادي", "Maadi", "القاهرة", "Cairo"),),
        streets=(Street("الجمهورية", "Gomhoria"),),
        products=products,
        units=units,
    )


def grid_geometry(plan) -> Geometry:
    """One 70x30 box per word on a 20-column grid per page; no overlaps, inside the page."""
    counters: dict[int, int] = {}
    words = []
    for word in plan.words:
        n = counters.get(word.page, 0)
        counters[word.page] = n + 1
        x, y = 20 + 38 * (n % 20), 30 + 35 * (n // 20)
        assert y + 24 <= PAGE.height, "toy page is full"
        words.append(WordBox(word.id, word.page, x, y, x + 34, y + 24))
    return Geometry(pages=(PAGE,) * plan.pages, words=tuple(words))


class FakeRenderer:
    """Same file layout and return type as ``render.render_with_page``, no browser.

    ``mutate(plan, geometry)`` may return a defective geometry; ``fail(plan)`` may return an
    exception to raise instead of rendering.
    """

    def __init__(
        self,
        mutate: Callable | None = None,
        fail: Callable | None = None,
    ) -> None:
        self.mutate, self.fail = mutate, fail
        self.rendered: list[str] = []

    def render(self, plan, out_dir: Path) -> RenderResult:
        root = Path(out_dir)
        for folder in ("html", "pdf", "images"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        html_path = root / "html" / f"{plan.doc_id}.html"
        html_path.write_text(plan.html, encoding="utf-8")
        pdf_path = root / "pdf" / f"{plan.doc_id}.pdf"
        pdf_path.write_bytes(b"%PDF-1.7")
        geometry = grid_geometry(plan)
        images = []
        for index in range(plan.pages):
            image = root / "images" / f"{plan.doc_id}_p{index}.png"
            page = Image.new("RGB", (PAGE.width, PAGE.height), "white")
            draw = ImageDraw.Draw(page)
            for word in geometry.words:
                if word.page == index:
                    draw.rectangle(
                        (word.x0 + 2, word.y0 + 2, word.x1 - 2, word.y1 - 2), fill="black"
                    )
            page.save(image, format="PNG")
            images.append(image)
        self.rendered.append(plan.doc_id)
        if self.fail is not None and (error := self.fail(plan)) is not None:
            raise error
        if self.mutate is not None:
            geometry = self.mutate(plan, geometry)
        return RenderResult(geometry, html_path, tuple(images), pdf_path)


@pytest.fixture
def make_pools():
    return toy_pools


@pytest.fixture
def make_renderer():
    return FakeRenderer


@pytest.fixture
def fonts_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "fonts" / "Amiri"
    folder.mkdir(parents=True)
    (folder / "Amiri-Regular.ttf").write_bytes(b"regular")
    (folder / "Amiri-Bold.ttf").write_bytes(b"bold")
    (folder / "OFL.txt").write_text("licence", encoding="utf-8")
    return tmp_path / "fonts"

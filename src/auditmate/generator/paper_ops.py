from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from auditmate.generator.degrade_spec import PageParams, ScannerProfile, rng_for
from auditmate.generator.geometry import WordBox


def text_ink_provenance(
    clean_page: Image.Image, words: Sequence[WordBox], threshold: int = 128
) -> np.ndarray:
    """Return a Boolean mask of dark pixels inside every generated text-word box.

    Call this on the clean browser raster, before adding paper effects. ``words`` must
    include all generated visible text, including labels as well as values.
    """
    if clean_page.mode not in {"RGB", "RGBA", "L"}:
        raise ValueError(f"unsupported page mode {clean_page.mode!r}")
    from auditmate.generator.degrade_geometry import word_ink_mask

    gray = np.asarray(clean_page.convert("L"), dtype=np.uint8)
    mask = word_ink_mask(gray, words, threshold)
    if not mask.any():
        raise ValueError("original text-ink mask is empty")
    return mask


def _tint(page: Image.Image, kind: str, strength: float) -> Image.Image:
    target = (255, 246, 225) if kind == "warm" else (238, 238, 238)
    return Image.blend(page, Image.new("RGB", page.size, target), strength)


def _mottle(page: Image.Image, amplitude: float, seed: int) -> Image.Image:
    if amplitude == 0:
        return page
    width, height = page.size
    rng = np.random.default_rng(seed)
    # A coarse field interpolated over the page gives mottling rather than pixel noise.
    coarse_size = (max(2, math.ceil(width / 48)), max(2, math.ceil(height / 48)))
    field = rng.normal(0.0, amplitude, size=(coarse_size[1], coarse_size[0])).astype(np.float32)
    texture = Image.fromarray(np.clip(field + 128, 0, 255).astype(np.uint8))
    texture = texture.resize((width, height), Image.Resampling.BICUBIC)
    delta = np.asarray(texture, dtype=np.int16) - 128
    pixels = np.asarray(page, dtype=np.int16)
    return Image.fromarray(np.clip(pixels + delta[:, :, None], 0, 255).astype(np.uint8))


def _fold(page: Image.Image, params: PageParams) -> Image.Image:
    if not params.folds:
        return page
    pixels = np.asarray(page, dtype=np.float32).copy()
    height, width = pixels.shape[:2]
    for fold in params.folds:
        horizontal = fold.orientation == "horizontal"
        length = height if horizontal else width
        centre = fold.position * length
        axis = np.arange(length, dtype=np.float32)
        distance = np.abs(axis - centre)
        profile = np.clip(1.0 - distance / max(fold.width / 2, 1), 0.0, 1.0)
        if horizontal:
            profile = profile[:, None, None]
        else:
            profile = profile[None, :, None]
        pixels *= 1.0 - profile * fold.darkening
        if fold.highlight:
            offset = max(1, fold.width // 2)
            highlight = np.clip(1.0 - np.abs(distance - offset) / max(offset / 2, 1), 0, 1)
            if horizontal:
                highlight = highlight[:, None, None]
            else:
                highlight = highlight[None, :, None]
            pixels += (255.0 - pixels) * highlight * fold.darkening * 0.35
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _stamp(page: Image.Image, params: PageParams) -> Image.Image:
    for stamp in params.stamps:
        layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        cx, cy = stamp.center
        radius = stamp.size / 2
        bounds = (round(cx - radius), round(cy - radius), round(cx + radius), round(cy + radius))
        color = (*stamp.color, round(255 * stamp.opacity))
        line_width = max(2, round(stamp.size / 24))
        if stamp.kind == "ring":
            draw.ellipse(bounds, outline=color, width=line_width)
            inner = (
                bounds[0] + line_width * 3,
                bounds[1] + line_width * 3,
                bounds[2] - line_width * 3,
                bounds[3] - line_width * 3,
            )
            if inner[2] > inner[0] and inner[3] > inner[1]:
                draw.ellipse(inner, outline=color, width=max(1, line_width // 2))
        else:
            draw.rectangle(bounds, outline=color, width=line_width)
        layer = layer.rotate(-stamp.angle, resample=Image.Resampling.BICUBIC, center=stamp.center)
        page = Image.alpha_composite(page.convert("RGBA"), layer).convert("RGB")
    return page


def _scribble(page: Image.Image, params: PageParams) -> Image.Image:
    for stroke in params.scribbles:
        p0, p1, p2, p3 = stroke.points
        points = []
        for i in range(65):
            t = i / 64
            u = 1 - t
            points.append(
                (
                    u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0],
                    u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1],
                )
            )
        draw = ImageDraw.Draw(page, "RGBA")
        draw.line(points, fill=(*stroke.color, 180), width=stroke.width, joint="curve")
    return page


def apply_paper_effects(
    clean_page: Image.Image,
    profile: ScannerProfile,
    params: PageParams,
    text_ink: np.ndarray,
    *,
    master_seed: int,
    doc_id: str,
) -> tuple[Image.Image, np.ndarray]:
    """Apply sampled paper effects and return the page plus unchanged text provenance.

    Mottling uses a dedicated deterministic stream; it cannot perturb sampling of other
    degradation operations. Geometry, scanner-bed fill, and scanner effects are excluded.
    """
    if clean_page.mode != "RGB":
        raise ValueError(f"paper effects require an RGB page, got {clean_page.mode!r}")
    if text_ink.shape != (clean_page.height, clean_page.width) or text_ink.dtype != np.bool_:
        raise ValueError("text_ink must be a Boolean mask with the clean page dimensions")
    provenance = text_ink.copy()
    if profile.level == "clean":
        return clean_page.copy(), provenance

    page = clean_page.copy()
    if profile.tint_kind is not None and profile.tint_strength:
        page = _tint(page, profile.tint_kind, profile.tint_strength)
    if profile.mottling_amplitude:
        seed = rng_for(master_seed, doc_id, params.page, "paper_mottling").getrandbits(64)
        page = _mottle(page, profile.mottling_amplitude, seed)
    page = _fold(page, params)
    page = _stamp(page, params)
    page = _scribble(page, params)
    return page, provenance

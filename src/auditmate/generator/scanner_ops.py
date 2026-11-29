"""Deterministic scanner-level image effects for generated document pages."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from auditmate.generator.degrade_spec import EdgeShadow, PageParams, ScannerProfile, rng_for


def _edge_shadow(page: Image.Image, shadow: EdgeShadow | None) -> Image.Image:
    if shadow is None or shadow.darkness == 0:
        return page
    pixels = np.asarray(page, dtype=np.float32).copy()
    height, width = pixels.shape[:2]
    horizontal_edge = shadow.edge in {"left", "right"}
    depth = width if horizontal_edge else height
    distance = np.arange(depth, dtype=np.float32)
    strength = np.clip(1.0 - distance / max(shadow.width, 1), 0.0, 1.0) ** 2
    if shadow.edge in {"right", "bottom"}:
        strength = strength[::-1]
    if horizontal_edge:
        factor = (1.0 - shadow.darkness * strength)[None, :, None]
        pixels *= factor
    else:
        factor = (1.0 - shadow.darkness * strength)[:, None, None]
        pixels *= factor
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _motion_blur(page: Image.Image, length: int, angle: float) -> Image.Image:
    if length <= 1:
        return page
    pixels = np.asarray(page, dtype=np.float32)
    dx, dy = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    radius = (length - 1) / 2
    offsets = [
        (int(round(dx * t)), int(round(dy * t))) for t in np.linspace(-radius, radius, length)
    ]
    pad_x = max(abs(x) for x, _ in offsets)
    pad_y = max(abs(y) for _, y in offsets)
    padded = np.pad(pixels, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
    height, width = pixels.shape[:2]
    shifted = [
        padded[pad_y + y : pad_y + y + height, pad_x + x : pad_x + x + width] for x, y in offsets
    ]
    return Image.fromarray(np.clip(np.mean(shifted, axis=0), 0, 255).astype(np.uint8))


def _resolution_loss(page: Image.Image, factor: float) -> Image.Image:
    if factor >= 1:
        return page
    width, height = page.size
    reduced = (max(1, round(width * factor)), max(1, round(height * factor)))
    return page.resize(reduced, Image.Resampling.BOX).resize(
        (width, height), Image.Resampling.LANCZOS
    )


def _noise(page: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return page
    rng = np.random.default_rng(seed)
    pixels = np.asarray(page, dtype=np.float32)
    noise = rng.normal(0.0, sigma, size=pixels.shape)
    return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))


def _saltpepper(page: Image.Image, density: float, seed: int) -> Image.Image:
    if density <= 0:
        return page
    rng = np.random.default_rng(seed)
    pixels = np.asarray(page, dtype=np.uint8).copy()
    height, width = pixels.shape[:2]
    mask = rng.random((height, width)) < density
    salt = rng.random((height, width)) < 0.5
    pixels[mask & salt] = 255
    pixels[mask & ~salt] = 0
    return Image.fromarray(pixels)


def _tone(page: Image.Image, contrast: float, brightness: float, gamma: float) -> Image.Image:
    pixels = np.asarray(page, dtype=np.float32)
    pixels = (pixels - 128.0) * contrast + 128.0 + brightness
    pixels = np.clip(pixels, 0.0, 255.0) / 255.0
    # Conventional display gamma: output = input ** (1 / gamma).
    pixels = np.power(pixels, 1.0 / gamma) * 255.0
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _grayscale(page: Image.Image) -> Image.Image:
    return page.convert("L").convert("RGB")


def _binarize(page: Image.Image, threshold: int) -> Image.Image:
    gray = np.asarray(page.convert("L"), dtype=np.uint8)
    binary = np.where(gray >= threshold, 255, 0).astype(np.uint8)
    return Image.fromarray(binary).convert("RGB")


def _jpeg(page: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    page.save(buffer, format="JPEG", quality=quality, subsampling=0, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def apply_scanner_effects(
    page: Image.Image,
    profile: ScannerProfile,
    params: PageParams,
    text_ink: np.ndarray,
    *,
    master_seed: int,
    doc_id: str,
) -> tuple[Image.Image, np.ndarray]:
    """Apply scanner effects in a fixed order and return unchanged text provenance.

    Order: edge shadow, Gaussian blur, motion blur, resolution loss, Gaussian noise,
    salt-and-pepper noise, contrast/brightness/gamma, grayscale, binarization, JPEG.
    Random pixel operations use independent seed streams by operation and page.
    """
    if page.mode != "RGB":
        raise ValueError(f"scanner effects require an RGB page, got {page.mode!r}")
    if text_ink.shape != (page.height, page.width) or text_ink.dtype != np.bool_:
        raise ValueError("text_ink must be a Boolean mask with the page dimensions")
    if not text_ink.any():
        raise ValueError("original text-ink mask is empty")
    provenance = text_ink.copy()
    if profile.level == "clean":
        return page.copy(), provenance

    result = _edge_shadow(page, params.shadow)
    if profile.blur_sigma > 0:
        result = result.filter(ImageFilter.GaussianBlur(profile.blur_sigma))
    if profile.motion_blur is not None:
        result = _motion_blur(result, *profile.motion_blur)
    if profile.resolution_factor is not None:
        result = _resolution_loss(result, profile.resolution_factor)

    noise_seed = rng_for(master_seed, doc_id, params.page, "scanner_noise").getrandbits(64)
    result = _noise(result, profile.noise_sigma, noise_seed)
    saltpepper_seed = rng_for(master_seed, doc_id, params.page, "scanner_saltpepper").getrandbits(
        64
    )
    result = _saltpepper(result, profile.saltpepper_density, saltpepper_seed)

    result = _tone(result, profile.contrast, profile.brightness, profile.gamma)
    if profile.grayscale:
        result = _grayscale(result)
    if profile.binarize_threshold is not None:
        result = _binarize(result, profile.binarize_threshold)
    if profile.jpeg_quality is not None:
        result = _jpeg(result, profile.jpeg_quality)
    return result, provenance

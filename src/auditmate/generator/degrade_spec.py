from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SPEC_VERSION = "1"
Level = Literal["clean", "mild", "moderate", "severe"]
LEVELS: tuple[Level, ...] = ("clean", "mild", "moderate", "severe")
BED_FILLS = ("white", "light_grey", "dark_grey")
FILL_RGB = {"white": (250, 250, 248), "light_grey": (205, 205, 205), "dark_grey": (72, 72, 72)}
STAMP_COLORS = ((30, 60, 170), (180, 30, 30), (25, 25, 25))
INK_COLORS = ((20, 30, 120), (20, 20, 20))
BOX = tuple[int, int, int, int]


class LevelSpec(BaseModel):
    """Distributions of every operation at one level. Zero or neutral values mean "off"."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # paper
    paper_tint_p: float = 0.0
    paper_tint_max: float = 0.0
    mottling_p: float = 0.0
    mottling_max: float = 0.0
    stamp_p: float = 0.0
    stamp_count: tuple[int, int] = (1, 2)
    stamp_opacity: tuple[float, float] = (0.35, 0.8)
    stamp_size: tuple[int, int] = (140, 320)
    stamp_over_text_share: float = 0.6
    scribble_p: float = 0.0
    scribble_strokes: tuple[int, int] = (1, 3)
    scribble_width: tuple[int, int] = (3, 7)
    fold_p: float = 0.0
    fold_width: tuple[int, int] = (6, 18)
    fold_darkening: tuple[float, float] = (0.04, 0.12)
    fold_vertical_share: float = 0.1
    # placement on the scanner bed (always applied when the level is not clean)
    rotation_sigma: float = 0.0
    rotation_max: float = 0.0
    translation_max: float = 0.0
    scale_range: tuple[float, float] = (1.0, 1.0)
    perspective_sigma: float = 0.0
    bed_fill_weights: dict[str, float] = Field(
        default_factory=lambda: {"white": 1.0, "light_grey": 0.0, "dark_grey": 0.0}
    )
    # scanner
    shadow_p: float = 0.0
    shadow_width: tuple[int, int] = (80, 300)
    shadow_darkness_max: float = 0.0
    blur_p: float = 0.0
    blur_sigma: tuple[float, float] = (0.0, 0.0)
    motion_blur_p: float = 0.0
    motion_length: tuple[int, int] = (3, 7)
    resolution_p: float = 0.0
    resolution_factor: tuple[float, float] = (1.0, 1.0)
    noise_sigma: tuple[float, float] = (0.0, 0.0)
    saltpepper_p: float = 0.0
    saltpepper_density_max: float = 0.0
    contrast_max: float = 0.0
    contrast_faded_share: float = 0.5
    brightness_max: float = 0.0
    gamma: tuple[float, float] = (1.0, 1.0)
    grayscale_p: float = 0.0
    binarize_p: float = 0.0
    binarize_jitter: int = 0
    jpeg_quality: tuple[int, int] = (95, 95)

    @model_validator(mode="after")
    def _consistent(self) -> LevelSpec:
        for name in type(self).model_fields:
            value = getattr(self, name)
            if name.endswith(("_p", "_share")) and not 0 <= value <= 1:
                raise ValueError(f"{name} must be a probability, got {value}")
            if isinstance(value, tuple) and value[0] > value[1]:
                raise ValueError(f"{name} must satisfy low <= high, got {value}")
            if isinstance(value, float) and name.endswith(("_max", "_sigma")) and value < 0:
                raise ValueError(f"{name} must not be negative")
        for name in (
            "stamp_count",
            "stamp_size",
            "scribble_strokes",
            "scribble_width",
            "fold_width",
            "shadow_width",
            "motion_length",
        ):
            if getattr(self, name)[0] < 1:
                raise ValueError(f"{name} values must be positive")
        for name in ("stamp_opacity", "fold_darkening"):
            low, high = getattr(self, name)
            if not 0 <= low <= high <= 1:
                raise ValueError(f"{name} values must be within 0..1")
        if self.binarize_jitter < 0:
            raise ValueError("binarize_jitter must not be negative")
        if self.scale_range[0] <= 0 or self.resolution_factor[0] <= 0 or self.gamma[0] <= 0:
            raise ValueError("scale_range, resolution_factor and gamma must be positive")
        if not (1 <= self.jpeg_quality[0] and self.jpeg_quality[1] <= 100):
            raise ValueError("jpeg_quality must be within 1..100")
        weights = self.bed_fill_weights
        if (
            not set(weights) <= set(BED_FILLS)
            or min(weights.values()) < 0
            or sum(weights.values()) <= 0
        ):
            raise ValueError("bed_fill_weights: known fills, non-negative, positive sum")
        return self


DEFAULT_LEVELS: dict[str, LevelSpec] = {
    "clean": LevelSpec(),
    "mild": LevelSpec(
        paper_tint_p=0.5,
        paper_tint_max=0.04,
        stamp_p=0.05,
        scribble_p=0.05,
        fold_p=0.05,
        rotation_sigma=0.3,
        rotation_max=0.8,
        translation_max=4.0,
        scale_range=(0.99, 1.01),
        perspective_sigma=0.0005,
        bed_fill_weights={"white": 0.5, "light_grey": 0.3, "dark_grey": 0.2},
        shadow_p=0.1,
        shadow_darkness_max=0.06,
        blur_p=0.6,
        blur_sigma=(0.3, 0.6),
        noise_sigma=(1.0, 3.0),
        contrast_max=0.05,
        brightness_max=3.0,
        gamma=(0.9, 1.1),
        grayscale_p=0.15,
        jpeg_quality=(85, 95),
    ),
    "moderate": LevelSpec(
        paper_tint_p=0.8,
        paper_tint_max=0.10,
        mottling_p=0.5,
        mottling_max=3.0,
        stamp_p=0.20,
        scribble_p=0.15,
        fold_p=0.15,
        rotation_sigma=0.8,
        rotation_max=2.0,
        translation_max=12.0,
        scale_range=(0.98, 1.02),
        perspective_sigma=0.0015,
        bed_fill_weights={"white": 0.5, "light_grey": 0.3, "dark_grey": 0.2},
        shadow_p=0.3,
        shadow_darkness_max=0.15,
        blur_p=1.0,
        blur_sigma=(0.6, 1.2),
        resolution_p=0.3,
        resolution_factor=(0.75, 0.9),
        noise_sigma=(3.0, 8.0),
        contrast_max=0.15,
        brightness_max=10.0,
        gamma=(0.8, 1.25),
        grayscale_p=0.3,
        jpeg_quality=(60, 85),
    ),
    "severe": LevelSpec(
        paper_tint_p=1.0,
        paper_tint_max=0.18,
        mottling_p=0.8,
        mottling_max=7.0,
        stamp_p=0.40,
        scribble_p=0.30,
        fold_p=0.30,
        rotation_sigma=1.6,
        rotation_max=4.0,
        translation_max=24.0,
        scale_range=(0.96, 1.02),
        perspective_sigma=0.004,
        bed_fill_weights={"white": 0.3, "light_grey": 0.3, "dark_grey": 0.4},
        shadow_p=0.5,
        shadow_darkness_max=0.30,
        blur_p=1.0,
        blur_sigma=(1.2, 2.2),
        motion_blur_p=0.2,
        resolution_p=0.6,
        resolution_factor=(0.5, 0.75),
        noise_sigma=(8.0, 16.0),
        saltpepper_p=0.4,
        saltpepper_density_max=0.002,
        contrast_max=0.3,
        contrast_faded_share=0.8,
        brightness_max=20.0,
        gamma=(0.7, 1.4),
        grayscale_p=0.4,
        binarize_p=0.08,
        binarize_jitter=20,
        jpeg_quality=(30, 60),
    ),
}


class DegradationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spec_version: str = SPEC_VERSION
    level_weights: dict[str, float] = Field(
        default_factory=lambda: {"clean": 0.15, "mild": 0.30, "moderate": 0.35, "severe": 0.20}
    )
    levels: dict[str, LevelSpec] = Field(default_factory=lambda: dict(DEFAULT_LEVELS))
    fit_margin: int = Field(default=6, ge=0)
    fit_min_scale: float = Field(default=0.94, gt=0, le=1)
    max_attempts: int = Field(default=8, ge=1)

    @field_validator("level_weights")
    @classmethod
    def _weights(cls, value: dict[str, float]) -> dict[str, float]:
        if not set(value) <= set(LEVELS):
            raise ValueError(f"level_weights: unknown levels {sorted(set(value) - set(LEVELS))}")
        if min(value.values(), default=-1) < 0 or sum(value.values()) <= 0:
            raise ValueError("level_weights: non-negative weights with a positive sum")
        return value

    @field_validator("levels")
    @classmethod
    def _all_levels(cls, value: dict[str, LevelSpec]) -> dict[str, LevelSpec]:
        if set(value) != set(LEVELS):
            raise ValueError(f"levels must define exactly {list(LEVELS)}")
        return value


def config_digest(config: DegradationConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# ------------------------------------------------------------------------------- seeds


def derive_seed(master_seed: int, doc_id: str, page: int | None, op: str, attempt: int = 0) -> int:
    key = f"{master_seed}:degrade:{doc_id}:{'-' if page is None else page}:{op}:{attempt}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def rng_for(
    master_seed: int, doc_id: str, page: int | None, op: str, attempt: int = 0
) -> random.Random:
    return random.Random(derive_seed(master_seed, doc_id, page, op, attempt))


def assign_level(master_seed: int, doc_id: str, weights: dict[str, float]) -> Level:
    keys = sorted(k for k, w in weights.items() if w > 0)
    rng = rng_for(master_seed, doc_id, None, "level")
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]  # type: ignore[return-value]


# ---------------------------------------------------------------------- sampled values


@dataclass(frozen=True)
class ScannerProfile:
    """Paper and scanner properties of one document, shared by its pages."""

    level: str
    tint_kind: str | None = None
    tint_strength: float = 0.0
    mottling_amplitude: float = 0.0
    blur_sigma: float = 0.0
    motion_blur: tuple[int, float] | None = None  # (length px, angle degrees)
    resolution_factor: float | None = None
    noise_sigma: float = 0.0
    saltpepper_density: float = 0.0
    contrast: float = 1.0
    brightness: float = 0.0
    gamma: float = 1.0
    grayscale: bool = False
    binarize_threshold: int | None = None
    jpeg_quality: int | None = None  # None: lossless PNG, as for clean documents

    @property
    def is_clean(self) -> bool:
        return self.level == "clean"


@dataclass(frozen=True)
class Stamp:
    kind: str  # "ring" or "box"
    center: tuple[float, float]
    size: int
    angle: float
    color: tuple[int, int, int]
    opacity: float
    over_text: bool


@dataclass(frozen=True)
class Stroke:
    points: tuple[tuple[float, float], ...]  # four Bezier control points
    width: int
    color: tuple[int, int, int]


@dataclass(frozen=True)
class Fold:
    orientation: str  # "horizontal" or "vertical"
    position: float  # fraction of the page height (horizontal) or width (vertical)
    width: int
    darkening: float
    highlight: bool


@dataclass(frozen=True)
class EdgeShadow:
    edge: str  # "left", "right", "top" or "bottom"
    width: int
    darkness: float


@dataclass(frozen=True)
class PageParams:
    """Placement and local damage of one page. Rotation is clockwise on screen, in degrees."""

    page: int
    attempt: int = 0
    rotation_deg: float = 0.0
    translation: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    corner_offsets: tuple[tuple[float, float], ...] = ((0.0, 0.0),) * 4  # TL, TR, BR, BL (px)
    fill: tuple[int, int, int] = FILL_RGB["white"]
    folds: tuple[Fold, ...] = ()
    stamps: tuple[Stamp, ...] = ()
    scribbles: tuple[Stroke, ...] = ()
    shadow: EdgeShadow | None = None

    @property
    def is_identity(self) -> bool:
        return (
            self.rotation_deg == 0
            and self.translation == (0.0, 0.0)
            and self.scale == 1
            and all(o == (0.0, 0.0) for o in self.corner_offsets)
        )


def _truncated_gauss(rng: random.Random, sigma: float, limit: float) -> float:
    if sigma <= 0 or limit <= 0:
        return 0.0
    for _ in range(100):
        value = rng.gauss(0.0, sigma)
        if abs(value) <= limit:
            return value
    return max(-limit, min(limit, rng.gauss(0.0, sigma)))


def sample_scanner_profile(
    config: DegradationConfig, level: str, master_seed: int, doc_id: str
) -> ScannerProfile:
    if level == "clean":
        return ScannerProfile(level="clean")
    spec = config.levels[level]

    def rng(op: str) -> random.Random:
        return rng_for(master_seed, doc_id, None, op)

    tint_rng = rng("tint")
    tint_applied = tint_rng.random() < spec.paper_tint_p
    tint_kind = tint_rng.choice(["warm", "grey"]) if tint_applied else None
    tint_strength = tint_rng.uniform(0.0, spec.paper_tint_max) if tint_applied else 0.0

    mottle_rng = rng("mottling")
    mottling = (
        mottle_rng.uniform(0.0, spec.mottling_max) if mottle_rng.random() < spec.mottling_p else 0.0
    )

    blur_rng = rng("blur")
    blur = blur_rng.uniform(*spec.blur_sigma) if blur_rng.random() < spec.blur_p else 0.0

    motion_rng = rng("motion")
    motion = None
    if motion_rng.random() < spec.motion_blur_p:
        motion = (motion_rng.randint(*spec.motion_length), motion_rng.uniform(0.0, 180.0))

    resolution_rng = rng("resolution")
    resolution = None
    if resolution_rng.random() < spec.resolution_p:
        resolution = resolution_rng.uniform(*spec.resolution_factor)

    noise = rng("noise").uniform(*spec.noise_sigma)

    sp_rng = rng("saltpepper")
    saltpepper = (
        sp_rng.uniform(0.0, spec.saltpepper_density_max)
        if sp_rng.random() < spec.saltpepper_p
        else 0.0
    )

    tone_rng = rng("tonal")
    low, high = (1.0 - spec.contrast_max, 1.0), (1.0, 1.0 + spec.contrast_max)
    contrast = tone_rng.uniform(*(low if tone_rng.random() < spec.contrast_faded_share else high))
    brightness = tone_rng.uniform(-spec.brightness_max, spec.brightness_max)
    gamma = tone_rng.uniform(*spec.gamma)

    grayscale = rng("grayscale").random() < spec.grayscale_p

    bin_rng = rng("binarize")
    binarize = None
    if bin_rng.random() < spec.binarize_p:
        binarize = 128 + bin_rng.randint(-spec.binarize_jitter, spec.binarize_jitter)

    quality = rng("jpeg").randint(*spec.jpeg_quality)

    return ScannerProfile(
        level=level,
        tint_kind=tint_kind,
        tint_strength=tint_strength,
        mottling_amplitude=mottling,
        blur_sigma=blur,
        motion_blur=motion,
        resolution_factor=resolution,
        noise_sigma=noise,
        saltpepper_density=saltpepper,
        contrast=contrast,
        brightness=brightness,
        gamma=gamma,
        grayscale=grayscale,
        binarize_threshold=binarize,
        jpeg_quality=quality,
    )


def sample_page_params(
    config: DegradationConfig,
    level: str,
    master_seed: int,
    doc_id: str,
    page: int,
    size: tuple[int, int],
    anchors: Sequence[BOX] = (),
    attempt: int = 0,
) -> PageParams:
    """Parameters of one page. ``anchors`` are the page's clean word boxes: stamps and
    scribbles are placed over them part of the time. ``attempt`` re-draws only the placement,
    never the damage."""
    if level == "clean":
        return PageParams(page=page, attempt=attempt)
    spec = config.levels[level]
    width, height = size

    def rng(op: str, with_attempt: bool = False) -> random.Random:
        return rng_for(master_seed, doc_id, page, op, attempt if with_attempt else 0)

    geo = rng("geometry", with_attempt=True)
    rotation = _truncated_gauss(geo, spec.rotation_sigma, spec.rotation_max)
    translation = (
        geo.uniform(-spec.translation_max, spec.translation_max),
        geo.uniform(-spec.translation_max, spec.translation_max),
    )
    scale = geo.uniform(*spec.scale_range)
    sigma_px = spec.perspective_sigma * width
    offsets = tuple(
        (
            _truncated_gauss(geo, sigma_px, 3 * sigma_px),
            _truncated_gauss(geo, sigma_px, 3 * sigma_px),
        )
        for _ in range(4)
    )

    fill_rng = rng("fill")
    fills = sorted(k for k, w in spec.bed_fill_weights.items() if w > 0)
    fill = FILL_RGB[fill_rng.choices(fills, weights=[spec.bed_fill_weights[k] for k in fills])[0]]

    folds: list[Fold] = []
    fold_rng = rng("fold")
    if fold_rng.random() < spec.fold_p:
        vertical = fold_rng.random() < spec.fold_vertical_share
        if vertical:
            position = fold_rng.uniform(0.35, 0.65)
        else:
            position = fold_rng.choice([1 / 3, 1 / 2]) + fold_rng.uniform(-0.06, 0.06)
        folds.append(
            Fold(
                orientation="vertical" if vertical else "horizontal",
                position=position,
                width=fold_rng.randint(*spec.fold_width),
                darkening=fold_rng.uniform(*spec.fold_darkening),
                highlight=fold_rng.random() < 0.7,
            )
        )

    def placement(r: random.Random, over_text_share: float) -> tuple[tuple[float, float], bool]:
        if anchors and r.random() < over_text_share:
            x0, y0, x1, y1 = r.choice(anchors)
            return ((x0 + x1) / 2 + r.uniform(-30, 30), (y0 + y1) / 2 + r.uniform(-30, 30)), True
        return (r.uniform(0.1 * width, 0.9 * width), r.uniform(0.1 * height, 0.9 * height)), False

    stamps: list[Stamp] = []
    stamp_rng = rng("stamp")
    if stamp_rng.random() < spec.stamp_p:
        for _ in range(stamp_rng.randint(*spec.stamp_count)):
            center, over_text = placement(stamp_rng, spec.stamp_over_text_share)
            stamps.append(
                Stamp(
                    kind=stamp_rng.choice(["ring", "box"]),
                    center=center,
                    size=stamp_rng.randint(*spec.stamp_size),
                    angle=stamp_rng.uniform(-25.0, 25.0),
                    color=stamp_rng.choice(STAMP_COLORS),
                    opacity=stamp_rng.uniform(*spec.stamp_opacity),
                    over_text=over_text,
                )
            )

    strokes: list[Stroke] = []
    scribble_rng = rng("scribble")
    if scribble_rng.random() < spec.scribble_p:
        for _ in range(scribble_rng.randint(*spec.scribble_strokes)):
            (cx, cy), _ = placement(scribble_rng, 0.5)
            points = tuple(
                (cx + scribble_rng.uniform(-90, 90), cy + scribble_rng.uniform(-40, 40))
                for _ in range(4)
            )
            strokes.append(
                Stroke(
                    points=points,
                    width=scribble_rng.randint(*spec.scribble_width),
                    color=scribble_rng.choice(INK_COLORS),
                )
            )

    shadow = None
    shadow_rng = rng("shadow")
    if shadow_rng.random() < spec.shadow_p:
        shadow = EdgeShadow(
            edge=shadow_rng.choice(["left", "right", "top", "bottom"]),
            width=shadow_rng.randint(*spec.shadow_width),
            darkness=shadow_rng.uniform(0.4 * spec.shadow_darkness_max, spec.shadow_darkness_max),
        )

    return PageParams(
        page=page,
        attempt=attempt,
        rotation_deg=rotation,
        translation=translation,
        scale=scale,
        corner_offsets=offsets,
        fill=fill,
        folds=tuple(folds),
        stamps=tuple(stamps),
        scribbles=tuple(strokes),
        shadow=shadow,
    )

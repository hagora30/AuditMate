from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from auditmate.generator.degrade_spec import PageParams
from auditmate.generator.geometry import PageSize, WordBox

EPS = 1e-6  # absorbs floating-point noise before rounding, as in geometry.py


def similarity_matrix(params: PageParams, size: PageSize, extra_scale: float = 1.0) -> np.ndarray:
    """Scale and rotate about the page centre, then translate. Positive rotation is clockwise
    on screen (the y axis points down)."""
    cx, cy = size.width / 2, size.height / 2
    angle = math.radians(params.rotation_deg)
    scale = params.scale * extra_scale
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    tx, ty = params.translation
    to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
    rotate_scale = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    back = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1]], dtype=float)
    return back @ rotate_scale @ to_origin


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The homography taking four source points to four destination points."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float), strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    solution = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    return np.append(solution, 1.0).reshape(3, 3)


def apply_homography(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    mapped = np.c_[pts, np.ones(len(pts))] @ matrix.T
    return mapped[:, :2] / mapped[:, 2:3]


def page_homography(params: PageParams, size: PageSize, extra_scale: float = 1.0) -> np.ndarray:
    """Similarity placement followed by the perspective corner offsets."""
    sim = similarity_matrix(params, size, extra_scale)
    if all(offset == (0.0, 0.0) for offset in params.corner_offsets):
        return sim
    w, h = size.width, size.height
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    moved = apply_homography(sim, src) + np.array(params.corner_offsets, dtype=float)
    return solve_homography(src, moved)


def pil_coefficients(matrix: np.ndarray) -> tuple[float, ...]:
    """Coefficients for ``Image.transform(..., Image.Transform.PERSPECTIVE, ...)``, which wants
    the map from output to input pixels, so the inverse of the page homography."""
    inverse = np.linalg.inv(matrix)
    inverse = inverse / inverse[2, 2]
    return tuple(float(v) for v in inverse.flatten()[:8])


def homography_record(matrix: np.ndarray) -> list[float]:
    """Row-major, for the sidecar."""
    return [float(v) for v in np.asarray(matrix, dtype=float).flatten()]


@dataclass(frozen=True)
class TransformedBox:
    id: str
    bbox: tuple[int, int, int, int]  # clipped to the canvas, pixels
    quad: tuple[float, ...]  # the transformed corners, TL TR BR BL, as x0 y0 ... x3 y3
    inflation: float  # axis-aligned bound area over quadrilateral area
    visible_fraction: float  # share of the unclipped bound that stays on the canvas


def _corners(words: Sequence[WordBox]) -> np.ndarray:
    return np.array(
        [[(w.x0, w.y0), (w.x1, w.y0), (w.x1, w.y1), (w.x0, w.y1)] for w in words], dtype=float
    )


def _shoelace(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def transform_words(
    matrix: np.ndarray, words: Sequence[WordBox], size: PageSize
) -> list[TransformedBox]:
    if not words:
        return []
    mapped = apply_homography(matrix, _corners(words).reshape(-1, 2)).reshape(-1, 4, 2)
    result = []
    for word, quad in zip(words, mapped, strict=True):
        lo, hi = quad.min(axis=0), quad.max(axis=0)
        x0, y0 = math.floor(lo[0] + EPS), math.floor(lo[1] + EPS)
        x1, y1 = math.ceil(hi[0] - EPS), math.ceil(hi[1] - EPS)
        raw_area = max(x1 - x0, 0) * max(y1 - y0, 0)
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, size.width), min(y1, size.height)
        clipped_area = max(cx1 - cx0, 0) * max(cy1 - cy0, 0)
        visible = clipped_area / raw_area if raw_area > 0 else 0.0
        bbox = (cx0, cy0, cx1, cy1) if clipped_area > 0 else (0, 0, 0, 0)
        inflation = float((hi[0] - lo[0]) * (hi[1] - lo[1])) / max(_shoelace(quad), 1e-9)
        result.append(
            TransformedBox(
                word.id, bbox, tuple(float(v) for v in quad.flatten()), inflation, visible
            )
        )
    return result


def fits(matrix: np.ndarray, words: Sequence[WordBox], size: PageSize, margin: int) -> bool:
    """Whether every transformed word box stays at least ``margin`` px inside the canvas."""
    if not words:
        return True
    points = apply_homography(matrix, _corners(words).reshape(-1, 2))
    return bool(
        points[:, 0].min() >= margin
        and points[:, 1].min() >= margin
        and points[:, 0].max() <= size.width - margin
        and points[:, 1].max() <= size.height - margin
    )


@dataclass(frozen=True)
class GeometryPlan:
    homography: np.ndarray
    fit_scale: float  # extra scale applied to make the words fit; 1.0 when none was needed
    ok: bool  # False: even the smallest allowed scale does not fit, so resample the placement


def plan_geometry(
    params: PageParams,
    words: Sequence[WordBox],
    size: PageSize,
    margin: int = 6,
    min_scale: float = 0.94,
    iterations: int = 30,
) -> GeometryPlan:
    """The placement of one page, shrunk about the centre when words would leave the canvas."""
    full = page_homography(params, size)
    if fits(full, words, size, margin):
        return GeometryPlan(full, 1.0, True)
    smallest = page_homography(params, size, min_scale)
    if not fits(smallest, words, size, margin):
        return GeometryPlan(smallest, min_scale, False)
    low, high = min_scale, 1.0
    for _ in range(iterations):
        mid = (low + high) / 2
        if fits(page_homography(params, size, mid), words, size, margin):
            low = mid
        else:
            high = mid
    return GeometryPlan(page_homography(params, size, low), low, True)


# ----------------------------------------------------------------------- ink coverage


def word_ink_mask(gray: np.ndarray, words: Sequence[WordBox], threshold: int = 128) -> np.ndarray:
    """Dark pixels that lie inside a word box. Table rules and stamp borders are left out."""
    inside = np.zeros(gray.shape, dtype=bool)
    for w in words:
        inside[max(w.y0, 0) : max(w.y1, 0), max(w.x0, 0) : max(w.x1, 0)] = True
    return inside & (np.asarray(gray) < threshold)


def box_mask(
    boxes: Sequence[TransformedBox], shape: tuple[int, int], dilate: int = 2
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for box in boxes:
        x0, y0, x1, y1 = box.bbox
        if x1 > x0 and y1 > y0:
            mask[max(y0 - dilate, 0) : y1 + dilate, max(x0 - dilate, 0) : x1 + dilate] = True
    return mask


def mask_coverage(ink: np.ndarray, boxes: np.ndarray) -> float:
    """Share of ``ink`` pixels that fall inside ``boxes``. No ink counts as fully covered."""
    total = int(ink.sum())
    return 1.0 if total == 0 else float((ink & boxes).sum()) / total

"""Mask helpers: RLE, polygons, IoU. NumPy / SciPy / scikit-image only.

Masks are 2-D bool arrays (H, W). RLE is the COCO *uncompressed* form:
``{"size": [H, W], "counts": [n0, n1, ...]}``: run lengths over the mask
flattened in column-major (Fortran) order, starting with a run of zeros.
The browser front end uses the same layout.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import draw, measure


def rle_encode(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    flat = mask.flatten(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": []}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    counts = np.diff(bounds).tolist()
    if flat[0]:
        counts = [0] + counts
    return {"size": [h, w], "counts": counts}


def rle_decode(rle: dict) -> np.ndarray:
    h, w = (int(v) for v in rle["size"])
    counts = np.asarray(rle["counts"], dtype=np.int64)
    if counts.size and (counts.min() < 0 or counts.sum() != h * w):
        raise ValueError("RLE counts do not match the mask size")
    if counts.size == 0:
        return np.zeros((h, w), dtype=bool)
    values = np.zeros(counts.size, dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts).reshape((h, w), order="F")


def rle_area(rle: dict) -> int:
    return int(sum(rle["counts"][1::2]))


def bbox_xywh(mask: np.ndarray) -> list[int]:
    """COCO box [x, y, width, height]; all zeros for an empty mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def polygon_to_mask(points, h: int, w: int) -> np.ndarray:
    """Rasterise one polygon given as [(x, y), ...] in pixel coordinates (pixel (0,0) spans [0,1]²)."""
    out = np.zeros((h, w), dtype=bool)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) >= 3:  # a pixel is inside when its centre is (PIL's polygon fill also takes every pixel the edge touches)
        rr, cc = draw.polygon(pts[:, 1] - 0.5, pts[:, 0] - 0.5, shape=(h, w))
        out[rr, cc] = True
    return out


def mask_to_polygons(mask: np.ndarray, tolerance: float = 0.5, min_area: int = 1) -> list[np.ndarray]:
    """Outer boundary of every connected region as an (N, 2) array of (x, y).

    Polygon formats cannot describe holes, so holes are filled here; use the RLE
    or PNG exports when holes matter. ``tolerance`` is the Douglas-Peucker
    distance in pixels (0 keeps every boundary vertex).
    """
    mask = ndimage.binary_fill_holes(np.asarray(mask, dtype=bool))
    if not mask.any():
        return []
    padded = np.pad(mask, 1).astype(np.float32)
    out = []
    for contour in measure.find_contours(padded, 0.5):
        if tolerance > 0:
            contour = measure.approximate_polygon(contour, tolerance)
        if len(contour) < 4:  # closed contour repeats its first point
            continue
        xy = contour[:-1, ::-1] - 1.0 + 0.5  # (row, col) -> (x, y), undo pad, pixel-edge coordinates
        if polygon_area(xy) < min_area:
            continue
        out.append(xy.astype(np.float64))
    return out


def polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def components(mask: np.ndarray, min_area: int = 1) -> list[np.ndarray]:
    """Split a mask into its 8-connected regions (largest first)."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    regions = [labels == i for i in range(1, n + 1)]
    regions = [r for r in regions if r.sum() >= min_area]
    return sorted(regions, key=lambda r: -int(r.sum()))


def inner_point(mask: np.ndarray, rng: np.random.Generator | None = None) -> tuple[float, float]:
    """A point well inside the mask, as (x, y).

    Without ``rng`` this is the pixel farthest from the boundary (what a careful
    annotator clicks). With ``rng`` the point is drawn at random, weighted towards
    the interior, which is how training clicks are simulated.
    """
    mask = np.asarray(mask, dtype=bool)
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    if rng is None:
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return float(x), float(y)
    weights = dist.ravel() ** 2
    idx = rng.choice(weights.size, p=weights / weights.sum())
    y, x = np.unravel_index(int(idx), dist.shape)
    return float(x), float(y)

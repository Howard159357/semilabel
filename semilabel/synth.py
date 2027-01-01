"""Synthetic demo data: SEM-like line/space images with four kinds of defect and exact masks.

The images are made up from scratch (NumPy only), so they can be published and the
reference masks are exact. They are a stand-in for real inspection images, not a
physical SEM simulation.

    semilabel-demo demo_project --n 24

writes demo_project/images/*.png and demo_project/gt/*.png (pixel value = class id).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .store import Project

CLASSES = [
    {"id": 1, "name": "particle", "color": "#ff4d4f"},
    {"id": 2, "name": "bridge", "color": "#36cfc9"},
    {"id": 3, "name": "break", "color": "#ffc53d"},
    {"id": 4, "name": "scratch", "color": "#9254de"},
]


def _rough(rng: np.random.Generator, n: int, amp: float, corr: float = 6.0) -> np.ndarray:
    r = ndimage.gaussian_filter1d(rng.normal(size=n), corr, mode="wrap")
    return r / (r.std() + 1e-9) * amp


def _rough_band(rng, lo: float, hi: float, n: int, amp: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    return lo + _rough(rng, n, amp, 3.0), hi + _rough(rng, n, amp, 3.0)


def make_sample(rng: np.random.Generator, size: int = 768) -> tuple[np.ndarray, np.ndarray]:
    """One image (uint8 grey) and its class-id mask (uint8)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    pitch = float(rng.integers(44, 76))
    lw = pitch * rng.uniform(0.42, 0.58)
    off = rng.uniform(0, pitch)
    lines = []  # (left edge(y), right edge(y))
    material = np.zeros((size, size), dtype=bool)
    for k in range(-1, int(size / pitch) + 2):
        left = k * pitch + off + _rough(rng, size, 1.3)
        right = k * pitch + off + lw + _rough(rng, size, 1.3)
        lines.append((left, right))
        material |= (xx >= left[:, None]) & (xx < right[:, None])

    gt = np.zeros((size, size), dtype=np.uint8)
    busy = np.zeros((size, size), dtype=bool)
    extra = np.zeros((size, size), dtype=np.float32)  # brightness added on top of the pattern

    def place(mask: np.ndarray, cls: int) -> bool:
        if mask.sum() < 40 or (ndimage.binary_dilation(mask, iterations=10) & busy).any():
            return False
        gt[mask] = cls
        busy[mask] = True
        return True

    margin = 40
    for _ in range(int(rng.integers(3, 7))):
        kind = int(rng.choice([1, 2, 3, 4], p=[0.3, 0.27, 0.27, 0.16]))
        for _attempt in range(20):
            if kind == 1:  # particle: irregular bright blob
                cx, cy = rng.uniform(margin, size - margin, size=2)
                radius = rng.uniform(7, 20)
                theta = np.arctan2(yy - cy, xx - cx)
                k1, k2 = rng.integers(2, 5), rng.integers(5, 9)
                wobble = 1 + 0.22 * np.sin(k1 * theta + rng.uniform(0, 6.3)) + 0.12 * np.sin(k2 * theta + rng.uniform(0, 6.3))
                blob = np.hypot(xx - cx, yy - cy) < radius * wobble
                if place(blob, 1):
                    soft = ndimage.gaussian_filter(blob.astype(np.float32), 1.5)
                    extra += rng.uniform(0.25, 0.45) * soft + 0.35 * ndimage.gaussian_gradient_magnitude(soft, 1.0)
                    break
            elif kind in (2, 3):  # bridge across a space / break in a line
                k = int(rng.integers(1, len(lines) - 2))
                y0 = rng.uniform(margin, size - margin)
                height = rng.uniform(10, 34)
                if kind == 2:
                    x_lo, x_hi = float(np.median(lines[k][1])) - 3, float(np.median(lines[k + 1][0])) + 3
                else:
                    x_lo, x_hi = float(np.median(lines[k][0])) - 3, float(np.median(lines[k][1])) + 3
                if x_lo < 4 or x_hi > size - 4:
                    continue
                top, bottom = _rough_band(rng, y0, y0 + height, size)
                region = (xx >= x_lo) & (xx <= x_hi) & (yy >= top[None, :]) & (yy <= bottom[None, :])
                changed = region & (~material if kind == 2 else material)
                if place(changed, kind):
                    material[changed] = kind == 2
                    break
            else:  # scratch: thin bright streak
                x, y = rng.uniform(margin, size - margin, size=2)
                angle, bend = rng.uniform(0, np.pi), rng.uniform(-0.012, 0.012)
                pts = []
                for _s in range(int(rng.uniform(70, 190) / 4)):
                    pts.append((float(x), float(y)))
                    x, y, angle = x + 4 * np.cos(angle), y + 4 * np.sin(angle), angle + bend * 4
                canvas = Image.new("L", (size, size), 0)
                ImageDraw.Draw(canvas).line(pts, fill=1, width=int(rng.integers(4, 7)), joint="curve")
                stroke = np.asarray(canvas, dtype=bool)
                if place(stroke, 4):
                    extra += rng.uniform(0.22, 0.38) * ndimage.gaussian_filter(stroke.astype(np.float32), 1.0)
                    break

    soft = ndimage.gaussian_filter(material.astype(np.float32), 1.6)
    edge = ndimage.gaussian_gradient_magnitude(soft, 1.0)
    img = 0.22 + 0.26 * soft + 0.50 * edge / (edge.max() + 1e-9) + extra
    img *= 1 + rng.uniform(-0.08, 0.08) * (xx / size - 0.5) + rng.uniform(-0.08, 0.08) * (yy / size - 0.5)
    img = ndimage.gaussian_filter(img, rng.uniform(0.7, 1.3))
    img = img + rng.normal(0, rng.uniform(0.035, 0.085), size=img.shape) * np.sqrt(np.clip(img, 0.05, None) / 0.4)
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8), gt


def make_project(root: str | Path, n: int = 24, size: int = 768, seed: int = 0) -> Project:
    project = Project(root)
    project.set_classes(CLASSES)
    (project.root / "gt").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        img, gt = make_sample(rng, size)
        Image.fromarray(img, mode="L").save(project.root / "images" / f"demo_{i:03d}.png")
        Image.fromarray(gt, mode="L").save(project.root / "gt" / f"demo_{i:03d}.png")
    return project


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Create a SemiLabel demo project with synthetic defect images.")
    ap.add_argument("project", help="folder to create")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    p = make_project(a.project, a.n, a.size, a.seed)
    print(f"wrote {a.n} images and reference masks to {p.root}")


if __name__ == "__main__":
    main()

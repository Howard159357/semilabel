"""Targets for the scripted demo operator: what a careful annotator would outline on each image.

Reads the reference masks of a project and writes, per image, the polygons to trace (one per
connected piece of the defect that is big enough to bother with) and the class to choose.
Used only by tools/sim_operator.mjs to drive the UI for a recording; it is not part of the tool.

    python tools/sim_targets.py PROJECT OUT.json --images 16
    python tools/sim_targets.py PROJECT OUT.json --images 16 --skip-hard --balance --copy-to DEMO

--skip-hard leaves out images a person would also find hard to label: a defect in several
separate pieces, or a line thinner than --min-width pixels. --balance takes the images in turn
from each class. --copy-to writes the chosen images, in that order, into a new project, so the
operator can step through them with the "next image" key.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from semilabel import masks as M
from semilabel.store import Project

MIN_PIECE = 40          # pixels; smaller specks are ignored everywhere


def main_class(gt: np.ndarray) -> int:
    return int(np.bincount(gt[gt > 0]).argmax())


def hard_reason(gt: np.ndarray, min_width: float = 20.0) -> str | None:
    """Why an image is hard to label by hand, or None. gt is the reference class map."""
    mask = gt == main_class(gt)
    pieces = M.components(mask, min_area=MIN_PIECE)
    if len(pieces) > 1:
        return f"{len(pieces)} separate pieces"
    if not pieces:
        return "no piece to outline"
    width = 2 * float(ndi.distance_transform_edt(pieces[0]).max())
    if width < min_width:
        return f"thin ({width:.0f} px wide)"
    return None


def choose(project: Project, n_images: int, skip_hard: bool = False, balance: bool = False,
           min_width: float = 20.0, exclude: tuple[str, ...] = ()) -> tuple[list[str], list[tuple[str, str]]]:
    """Image names to use, in order, and the (name, reason) of images left out."""
    usable, skipped = [], []
    for name in project.image_names():
        if any(x in name for x in exclude):
            skipped.append((name, "excluded by name"))
            continue
        gt = project.load_gt(name)
        if gt is None or not gt.any():
            continue
        if skip_hard:
            why = hard_reason(gt, min_width)
            if why:
                skipped.append((name, why))
                continue
        usable.append((name, main_class(gt)))
        if not balance and len(usable) == n_images:
            break
    if not balance:
        return [n for n, _ in usable], skipped
    by_class: OrderedDict[int, list[str]] = OrderedDict()
    for name, c in usable:
        by_class.setdefault(c, []).append(name)
    order = []
    while len(order) < n_images and any(by_class.values()):
        for names in by_class.values():
            if names and len(order) < n_images:
                order.append(names.pop(0))
    return order, skipped


def copy_project(src: Project, names: list[str], dest: Path) -> tuple[Project, list[str]]:
    """A new project holding only `names`, renumbered so they sort in the given order."""
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} already exists and is not empty")
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "gt").mkdir(exist_ok=True)
    meta = json.loads((src.root / "project.json").read_text(encoding="utf-8"))
    meta["sets"] = ["manual", "assist"]
    (dest / "project.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    for extra in ("ATTRIBUTION.md",):
        if (src.root / extra).exists():
            shutil.copy2(src.root / extra, dest / extra)
    new_names = []
    for i, name in enumerate(names):
        stem = Path(name).stem.split("_", 1)[-1]                  # drop the old order prefix
        new = f"{i:03d}_{stem}{Path(name).suffix}"
        shutil.copy2(src.image_path(name), dest / "images" / new)
        shutil.copy2(src.gt_path(name), dest / "gt" / (Path(new).stem + ".png"))
        new_names.append(new)
    return Project(dest), new_names


def targets(project: Project, n_images: int, tolerance: float, max_pieces: int,
            names: list[str] | None = None) -> list[dict]:
    out = []
    for name in (names if names is not None else project.image_names()[:n_images]):
        gt = project.load_gt(name)
        if gt is None or not gt.any():
            continue
        class_id = main_class(gt)
        pieces = sorted(M.components(gt == class_id, min_area=MIN_PIECE), key=lambda c: -int(c.sum()))
        if not pieces:
            continue
        biggest = int(pieces[0].sum())
        pieces = [c for c in pieces if c.sum() >= 0.08 * biggest][:max_pieces]
        objects = []
        for c in pieces:
            polys = M.mask_to_polygons(c, tolerance=tolerance, min_area=20)
            if not polys:
                continue
            poly = max(polys, key=M.polygon_area)
            x, y = M.inner_point(c)
            objects.append({"polygon": np.round(poly, 1).tolist(), "area": int(c.sum()), "inner": [float(x), float(y)]})
        x, y = M.inner_point(pieces[0])
        out.append({"name": name, "class_id": class_id, "objects": objects, "inner": [float(x), float(y)],
                    "vertices": sum(len(o["polygon"]) for o in objects)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project")
    ap.add_argument("out")
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--tolerance", type=float, default=2.5, help="polygon simplification in pixels")
    ap.add_argument("--max-pieces", type=int, default=4)
    ap.add_argument("--skip-hard", action="store_true", help="leave out multi-piece defects and thin lines")
    ap.add_argument("--min-width", type=float, default=20.0, help="with --skip-hard: thinner defects are left out")
    ap.add_argument("--balance", action="store_true", help="take images from each class in turn")
    ap.add_argument("--exclude", action="append", default=[], metavar="TEXT",
                    help="leave out images whose name contains TEXT (repeatable), e.g. a reference you judge unfair")
    ap.add_argument("--copy-to", help="write the chosen images into this new project and target it")
    a = ap.parse_args()
    project = Project(a.project)
    names, skipped = choose(project, a.images, a.skip_hard, a.balance, a.min_width, tuple(a.exclude))
    for name, why in skipped:
        print(f"skipped {name}: {why}")
    if a.copy_to:
        project, names = copy_project(project, names, Path(a.copy_to))
        print(f"copied {len(names)} images to {a.copy_to}")
    t = targets(project, len(names), a.tolerance, a.max_pieces, names=names)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(t, f)
    for im in t:
        print(f"{im['name']}  class {im['class_id']}  {len(im['objects'])} piece(s)  {im['vertices']} vertices")


if __name__ == "__main__":
    main()

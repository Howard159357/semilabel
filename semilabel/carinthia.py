"""Build a SemiLabel project from a local copy of the Carinthia-S dataset (real SEM defect images).

Carinthia-S: C. Kofler and V. Hasić, "Carinthia-S dataset", Zenodo, 2025,
doi:10.5281/zenodo.16895427, licence CC BY 4.0. 4,591 SEM images (480 x 480) of defects on
unstructured wafers, each with an expert-validated binary mask and a defect class 1-6.

The data is not shipped with this repository. Download ``data.zip`` from the Zenodo record,
unpack it, and point this command at the folder that contains ``carinthia-s.csv``:

    semilabel-carinthia path/to/carinthia-s/data carinthia_project --per-class 30

The reference masks go to <project>/gt (pixel value = class id) and are used only for the
IoU column of the stats panel and for semilabel-bench.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .store import Project

DOI = "10.5281/zenodo.16895427"

# Classes exactly as the dataset defines them: the labels "1" .. "6", with no names.
CLASSES = [
    {"id": 1, "name": "1", "color": "#ff7a45"},
    {"id": 2, "name": "2", "color": "#36cfc9"},
    {"id": 3, "name": "3", "color": "#ff4d4f"},
    {"id": 4, "name": "4", "color": "#ffc53d"},
    {"id": 5, "name": "5", "color": "#9254de"},
    {"id": 6, "name": "6", "color": "#73d13d"},
]
EMPTY_CLASS = 6  # "no visible defects" (SEM tool misaligned): its masks are empty, so its images are left out

ATTRIBUTION = """# Data in this project

Images and reference masks are a subset of the **Carinthia-S dataset**:

> C. Kofler and V. Hasić, "Carinthia-S dataset", Zenodo, 2025. doi:{doi}
> Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

Carinthia-S adds segmentation masks to the Carinthia dataset
(C. Kofler et al., "Carinthia dataset", Zenodo, 2024, doi:10.5281/zenodo.10715190, CC BY 4.0).

Changes made when building this project (`semilabel-carinthia`, seed {seed}):

- {n} of the 4,591 images were selected: {per_class} per defect class at most, drawn at random. Class 6
  ("no visible defects") is left out.
- Images are copied unchanged and renamed `<order>_c<class>_<first 8 characters of the original name>.jpg`.
- Masks in `gt/` are the dataset's masks thresholded at 127 and written with the class number as pixel
  value (0 = background).
- The class list is the dataset's own: labels 1-6, which the dataset does not name. Class 6 is in the
  list for completeness; none of its images are in this project.

Selected images per class: {counts}
"""


def read_table(source: Path) -> list[dict]:
    table = source / "carinthia-s.csv"
    if not table.exists():
        raise FileNotFoundError(f"{table} not found: pass the folder that contains carinthia-s.csv, images/ and masks/")
    with open(table, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    if not rows or not {"image_path", "mask_path", "filename", "label"} <= set(rows[0]):
        raise ValueError(f"{table} does not look like the Carinthia-S table (image_path;mask_path;filename;label)")
    return rows


def build(source: str | Path, project_dir: str | Path, per_class: int = 30, seed: int = 0) -> tuple[Project, dict[int, int]]:
    source, project_dir = Path(source), Path(project_dir)
    rows = read_table(source)
    if (project_dir / "images").exists() and any((project_dir / "images").iterdir()):
        raise FileExistsError(f"{project_dir} already has images; choose a new folder")
    by_class: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[int(r["label"])].append(r)
    rng = np.random.default_rng(seed)
    chosen = []
    for c in CLASSES:
        if c["id"] == EMPTY_CLASS:
            continue
        pool = sorted(by_class.get(c["id"], []), key=lambda r: r["filename"])
        chosen += [pool[i] for i in sorted(rng.permutation(len(pool))[:per_class])]
    if not chosen:
        raise ValueError("no images of classes 1-5 found in the table")
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]  # mix the classes in the image list

    project = Project(project_dir)
    project.set_classes(CLASSES)
    (project.root / "gt").mkdir(exist_ok=True)
    counts: dict[int, int] = defaultdict(int)
    for k, r in enumerate(chosen):
        label = int(r["label"])
        src_img = (source / r["image_path"]).resolve()
        src_mask = (source / r["mask_path"]).resolve()
        if source.resolve() not in src_img.parents or source.resolve() not in src_mask.parents:
            raise ValueError(f"path outside the dataset folder in the table: {r['image_path']}")
        stem = f"{k:03d}_c{label}_{r['filename'][:8]}"
        shutil.copyfile(src_img, project.root / "images" / f"{stem}{src_img.suffix.lower()}")
        with Image.open(src_mask) as m:
            fg = np.asarray(m.convert("L")) > 127
        Image.fromarray((fg * label).astype(np.uint8), mode="L").save(project.root / "gt" / f"{stem}.png")
        counts[label] += 1
    (project.root / "ATTRIBUTION.md").write_text(
        ATTRIBUTION.format(doi=DOI, seed=seed, n=len(chosen), per_class=per_class,
                           counts=", ".join(f"class {c}: {n}" for c, n in sorted(counts.items()))), encoding="utf-8")
    return project, dict(counts)


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):   # a legacy console code page cannot print every author name
        stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Create a SemiLabel project from a local Carinthia-S download (CC BY 4.0).")
    ap.add_argument("source", help="folder containing carinthia-s.csv, images/ and masks/")
    ap.add_argument("project", help="project folder to create")
    ap.add_argument("--per-class", type=int, default=30, help="images per defect class at most (default 30)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        project, counts = build(a.source, a.project, a.per_class, a.seed)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(f"wrote {sum(counts.values())} images to {project.root}  (per class: {counts})")
    print(f"data: Carinthia-S, Kofler and Hasić, doi:{DOI}, CC BY 4.0; see ATTRIBUTION.md in the project")


if __name__ == "__main__":
    main()

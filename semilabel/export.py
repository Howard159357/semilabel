"""Exporters: one annotation set -> the label files a given model family expects.

Every exporter gets a folder and a list of annotations and writes a complete,
self-describing dataset there. ``FORMATS`` is also what the UI lists.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import guide as G, masks as M
from .store import open_image, orientation, Project, semantic_map

FORMATS = {
    "semantic_png": {
        "title": "Semantic PNG (class-index mask)",
        "for": "U-Net, DeepLab, SegFormer, MMSegmentation, HF semantic segmentation",
        "what": "masks/<image>.png, one 8-bit value per pixel = class id (0 = background); classes.txt lists the ids.",
    },
    "binary_png": {
        "title": "Binary PNG per class",
        "for": "single-class U-Net, classic pipelines, SAM fine-tuning scripts",
        "what": "masks/<class>/<image>.png with 0 = background, 255 = that class.",
    },
    "instance_png": {
        "title": "Instance PNG (16-bit ids)",
        "for": "instance / panoptic pipelines that read id maps (Cityscapes-style)",
        "what": "instances/<image>.png, 16-bit, pixel = object id; <image>.json maps each id to its class.",
    },
    "coco": {
        "title": "COCO JSON",
        "for": "Mask R-CNN, Detectron2, MMDetection, Mask2Former, SAM / SAM 2 fine-tuning",
        "what": "annotations.json with one polygon (or RLE) and box per object, plus images/.",
    },
    "yolo_seg": {
        "title": "YOLO segmentation",
        "for": "Ultralytics YOLO segmentation models (YOLOv8-seg, YOLO11-seg, ...)",
        "what": "labels/<image>.txt, one line per object: class index and normalised polygon; data.yaml.",
    },
    "labelme": {
        "title": "LabelMe JSON",
        "for": "LabelMe, X-AnyLabeling and tools that import LabelMe polygons",
        "what": "<image>.json next to each image, one polygon shape per object.",
    },
}


def _hex_rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _copy_images(project: Project, anns: list[dict], folder: Path) -> None:
    """Copy the images; one with an EXIF rotation is written upright, as its masks are."""
    folder.mkdir(parents=True, exist_ok=True)
    for a in anns:
        src = project.image_path(a["image"])
        with open_image(src) as im:
            if orientation(im) == 1:
                shutil.copy2(src, folder / a["image"])
                continue
            up = ImageOps.exif_transpose(im)
            up.save(folder / a["image"], **({"quality": 95} if src.suffix.lower() in (".jpg", ".jpeg") else {}))


def _polygons(obj: dict, tolerance: float) -> list[np.ndarray]:
    return M.mask_to_polygons(M.rle_decode(obj["rle"]), tolerance=tolerance)


def export_semantic_png(project: Project, anns: list[dict], out: Path, opts: dict) -> None:
    (out / "masks").mkdir(parents=True, exist_ok=True)
    palette = [0] * 768
    for c in project.classes:
        palette[c["id"] * 3: c["id"] * 3 + 3] = _hex_rgb(c["color"])
    for a in anns:
        im = Image.fromarray(semantic_map(a), mode="P")  # palette PNG: stored value is the class id, colours are only for viewing
        im.putpalette(palette)
        im.save(out / "masks" / (Path(a["image"]).stem + ".png"))
    lines = ["0 background"] + [f"{c['id']} {c['name']}" for c in project.classes]
    (out / "classes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if opts.get("copy_images", True):
        _copy_images(project, anns, out / "images")


def export_binary_png(project: Project, anns: list[dict], out: Path, opts: dict) -> None:
    for c in project.classes:
        folder = out / "masks" / _folder_name(c)
        folder.mkdir(parents=True, exist_ok=True)
        for a in anns:
            m = (semantic_map(a) == c["id"]).astype(np.uint8) * 255
            Image.fromarray(m, mode="L").save(folder / (Path(a["image"]).stem + ".png"))
    if opts.get("copy_images", True):
        _copy_images(project, anns, out / "images")


def export_instance_png(project: Project, anns: list[dict], out: Path, opts: dict) -> None:
    (out / "instances").mkdir(parents=True, exist_ok=True)
    names = {c["id"]: c["name"] for c in project.classes}
    for a in anns:
        ids = np.zeros((a["height"], a["width"]), dtype=np.uint16)
        table = []
        for k, o in enumerate(a["objects"], start=1):
            ids[M.rle_decode(o["rle"])] = k
            table.append({"id": k, "class_id": o["class_id"], "class": names.get(o["class_id"], "")})
        stem = Path(a["image"]).stem
        Image.fromarray(ids).save(out / "instances" / f"{stem}.png")
        (out / "instances" / f"{stem}.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    if opts.get("copy_images", True):
        _copy_images(project, anns, out / "images")


def coco_dict(project: Project, anns: list[dict], segmentation: str = "polygon", tolerance: float = 0.5) -> dict:
    images, annotations = [], []
    for i, a in enumerate(anns, start=1):
        images.append({"id": i, "file_name": a["image"], "width": a["width"], "height": a["height"]})
        for o in a["objects"]:
            if segmentation == "rle":
                seg = o["rle"]
            else:
                seg = [[round(float(v), 2) for v in p.ravel()] for p in _polygons(o, tolerance)]
                if not seg:
                    continue
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": o["class_id"],
                                "segmentation": seg, "bbox": o["bbox"], "area": o["area"], "iscrowd": 0})
    cats = [{"id": c["id"], "name": c["name"], "supercategory": ""} for c in project.classes]
    return {"info": {"description": "exported by SemiLabel"}, "licenses": [], "images": images,
            "annotations": annotations, "categories": cats}


def export_coco(project: Project, anns: list[dict], out: Path, opts: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    data = coco_dict(project, anns, opts.get("coco_segmentation", "polygon"), float(opts.get("tolerance", 0.5)))
    (out / "annotations.json").write_text(json.dumps(data), encoding="utf-8")
    if opts.get("copy_images", True):
        _copy_images(project, anns, out / "images")


def yolo_lines(project: Project, ann: dict, tolerance: float = 0.5) -> list[str]:
    index = {c["id"]: i for i, c in enumerate(project.classes)}
    w, h = ann["width"], ann["height"]
    lines = []
    for o in ann["objects"]:
        for p in _polygons(o, tolerance):  # one line per connected region
            xy = np.clip(p / np.array([w, h]), 0, 1)
            lines.append(f"{index[o['class_id']]} " + " ".join(f"{v:.6f}" for v in xy.ravel()))
    return lines


def export_labelme(project: Project, anns: list[dict], out: Path, opts: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = {c["id"]: c["name"] for c in project.classes}
    tol = float(opts.get("tolerance", 0.5))
    for a in anns:
        shapes = []
        for o in a["objects"]:
            for p in _polygons(o, tol):
                shapes.append({"label": names.get(o["class_id"], str(o["class_id"])),
                               "points": [[round(float(x), 2), round(float(y), 2)] for x, y in p],
                               "group_id": None, "description": "", "shape_type": "polygon", "flags": {}})
        doc = {"version": "5.4.1", "flags": {}, "shapes": shapes, "imagePath": a["image"], "imageData": None,
               "imageHeight": a["height"], "imageWidth": a["width"]}
        (out / (Path(a["image"]).stem + ".json")).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    _copy_images(project, anns, out)  # LabelMe expects the image next to its JSON


_EXPORTERS = {"semantic_png": export_semantic_png, "binary_png": export_binary_png,
              "instance_png": export_instance_png, "coco": export_coco, "labelme": export_labelme}


def _folder_name(c: dict) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in c["name"])
    return f"{c['id']}_{safe}" if safe else str(c["id"])


def split_train_val(anns: list[dict], val_fraction: float, seed: int = 0) -> dict[str, list[dict]]:
    """{"train": [...], "val": [...]}, or {"": anns} when no split is asked for."""
    if val_fraction <= 0 or len(anns) < 2:
        return {"": anns}
    order = np.random.default_rng(seed).permutation(len(anns))
    n_val = min(len(anns) - 1, max(1, round(len(anns) * val_fraction)))
    val = {int(i) for i in order[:n_val]}
    return {"train": [a for i, a in enumerate(anns) if i not in val], "val": [a for i, a in enumerate(anns) if i in val]}


def export(project: Project, set_name: str, formats: list[str], opts: dict | None = None, out_root: Path | None = None) -> dict:
    """Write the chosen formats. Returns {"root", "images", "objects", "formats": {name: folder}}.

    opts: val_fraction (0..0.9), seed, only_done, include_empty (images marked done with no object,
    i.e. negatives; default on), copy_images, coco_segmentation ("polygon" | "rle"),
    tolerance (polygon simplification in pixels), zip.
    """
    opts = dict(opts or {})
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise ValueError(f"unknown export format(s): {unknown}; choose from {list(FORMATS)}")
    anns = project.labelled(set_name, done_only=bool(opts.get("only_done", False)),
                            include_empty_done=bool(opts.get("include_empty", True)))
    if not anns:
        raise ValueError(f"set {set_name!r} has nothing to export")
    root = Path(out_root) if out_root else project.root / "exports" / f"{set_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    splits = split_train_val(anns, float(opts.get("val_fraction", 0.0)), int(opts.get("seed", 0)))
    written = {}
    for fmt in formats:
        base = root / fmt
        if fmt == "yolo_seg":
            _export_yolo(project, splits, base, opts)
        else:
            for split, items in splits.items():
                _EXPORTERS[fmt](project, items, base / split if split else base, opts)
        written[fmt] = str(base)
    summary = {"root": str(root), "images": len(anns), "objects": sum(len(a["objects"]) for a in anns),
               "empty": sum(1 for a in anns if not a["objects"]),
               "formats": written, "split": {k or "all": len(v) for k, v in splits.items()}}
    attribution = project.root / "ATTRIBUTION.md"
    if attribution.is_file():  # the data's licence terms travel with the data
        shutil.copyfile(attribution, root / "ATTRIBUTION.md")
    summary["guide"] = str(G.write(project, set_name, formats, splits, opts, root))
    # paths relative to the export folder: the file stays right when the folder is moved or shared
    portable = {**summary, "root": ".", "formats": {f: f for f in written}, "guide": "README.md"}
    (root / "export.json").write_text(json.dumps({**portable, "set": set_name, "options": opts}, indent=1), encoding="utf-8")
    if opts.get("zip"):
        summary["zip"] = shutil.make_archive(str(root), "zip", root_dir=root)
    return summary


def _export_yolo(project: Project, splits: dict[str, list[dict]], base: Path, opts: dict) -> None:
    tol = float(opts.get("tolerance", 0.5))
    for split, items in splits.items():
        split = split or "train"
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)
        for a in items:
            (base / "labels" / split / (Path(a["image"]).stem + ".txt")).write_text(
                "\n".join(yolo_lines(project, a, tol)) + "\n", encoding="utf-8")
        _copy_images(project, items, base / "images" / split)  # YOLO finds labels from the image path
    val = "images/val" if "val" in splits else "images/train"
    # no "path:" line: Ultralytics then takes the folder of data.yaml, so the export can be moved or unzipped anywhere
    # quoted, so names like "1" stay strings and names with ":" or "#" do not break the YAML
    names = "\n".join(f"  {i}: {json.dumps(c['name'], ensure_ascii=False)}" for i, c in enumerate(project.classes))
    (base / "data.yaml").write_text(f"train: images/train\nval: {val}\nnames:\n{names}\n", encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Export a SemiLabel annotation set.")
    ap.add_argument("project")
    ap.add_argument("--set", default="assist")
    ap.add_argument("--format", nargs="+", default=["coco"], choices=list(FORMATS))
    ap.add_argument("--out", default=None, help="output folder (default: <project>/exports/<set>_<time>)")
    ap.add_argument("--val-fraction", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coco-segmentation", choices=["polygon", "rle"], default="polygon")
    ap.add_argument("--tolerance", type=float, default=0.5)
    ap.add_argument("--only-done", action="store_true")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args(argv)
    if not (Path(a.project) / "project.json").exists():
        raise SystemExit(f"not a SemiLabel project: {a.project}")
    res = export(Project(a.project), a.set, a.format,
                 {"val_fraction": a.val_fraction, "seed": a.seed, "coco_segmentation": a.coco_segmentation,
                  "tolerance": a.tolerance, "only_done": a.only_done, "zip": a.zip}, a.out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""README.md written into every export folder: which folder to use for which model, how the
classes are numbered in each format, and the shortest code that loads the files.

The guide is generated from the export that was actually written (its formats, split,
classes and paths), so the snippets can be copied and run as they are.
"""
from __future__ import annotations

import time
from pathlib import Path

# (who uses it, one-line description of the files), shown in the "Which folder" table
USE = {
    "semantic_png": ("U-Net, DeepLab, SegFormer, MMSegmentation, Hugging Face semantic segmentation",
                     "one PNG per image, pixel value = class id"),
    "binary_png": ("single-class U-Net, classic pipelines, scripts that take one 0/255 mask per class",
                   "one 0/255 PNG per image and class"),
    "instance_png": ("instance / panoptic pipelines that read id maps (Cityscapes-style)",
                     "one 16-bit PNG per image, pixel value = object id, plus a JSON per image"),
    "coco": ("Mask R-CNN, Detectron2, MMDetection, Mask2Former, SAM / SAM 2 fine-tuning",
             "one annotations.json per split"),
    "yolo_seg": ("Ultralytics YOLOv8-seg, YOLO11-seg", "one .txt per image plus data.yaml"),
    "labelme": ("LabelMe, X-AnyLabeling (to review or edit the labels)", "one JSON next to each image"),
}
ORDER = ["semantic_png", "binary_png", "instance_png", "coco", "yolo_seg", "labelme"]


def _folder_name(c: dict) -> str:  # same rule as export._folder_name
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in c["name"])
    return f"{c['id']}_{safe}" if safe else str(c["id"])


def _split_dirs(base: Path, splits: dict) -> list[tuple[str, Path]]:
    return [(s or "all", base / s if s else base) for s in splits]


def _p(path: Path) -> str:
    return path.as_posix()


def _imgsz(anns: list[dict]) -> int:
    side = max(max(a["width"], a["height"]) for a in anns)
    return int(-(-side // 32) * 32)  # YOLO wants a multiple of 32


def build(project, set_name: str, formats: list[str], splits: dict, opts: dict, root: Path) -> str:
    anns = [a for items in splits.values() for a in items]
    classes = project.classes
    used = {o["class_id"] for a in anns for o in a["objects"]}
    max_id = max([c["id"] for c in classes] + [0])
    n_cls = len(classes)
    first = next(iter(splits))  # "" (no split) or "train"
    tol = float(opts.get("tolerance", 0.5))
    seg = opts.get("coco_segmentation", "polygon")
    stem = Path(splits[first][0]["image"]).stem  # a real image, so the snippets run as they are
    n_empty = sum(1 for a in anns if not a["objects"])
    split_txt = ", ".join(f"{k or 'all'}: {len(v)} images" for k, v in splits.items())

    L = [f"# SemiLabel export: set `{set_name}`", "",
         f"Written {time.strftime('%Y-%m-%d %H:%M')} from project `{project.root.name}`: "
         f"{len(anns)} images, {sum(len(a['objects']) for a in anns)} objects ({split_txt}).", "",
         *([f"{n_empty} of the images were marked done with no object: they are included as negative examples "
            "(an all-zero mask, an empty YOLO label file, a COCO image without annotations).", ""] if n_empty else []),
         "The code below is written to run from this export folder, the one that holds this README: it starts "
         "from `export = Path(\".\")`. To run it from anywhere else, put the folder's path there. No file in "
         "this export holds a full path, so the folder can be moved, zipped and shared as it is.", "",
         *(["> **Data licence.** The images in this project come with terms of use: see `ATTRIBUTION.md` next to "
            "this file, and keep it with the data when you share it.", ""]
           if (project.root / "ATTRIBUTION.md").is_file() else [])]
    if "" in splits:
        L += ["> **No validation split.** Every image is in one folder. If you train on this export, "
              "evaluate on images that are not in it, or export again with a validation split.", ""]

    # --- which folder
    L += ["## Which folder do I use?", "", "| You are training | Use this folder | What is inside |", "|---|---|---|"]
    for f in ORDER:
        if f in formats:
            L.append(f"| {USE[f][0]} | `{f}/` | {USE[f][1]} |")
    rest = [f for f in ORDER if f not in formats]
    if rest:
        L += ["", "Not in this export (tick them in the Export dialog if you need them): "
              + ", ".join(f"`{f}`" for f in rest) + "."]
    L.append("")

    # --- classes
    L += ["## Class numbers", "",
          "The formats number the classes differently. Use this table when you set the number of classes "
          "or read the predictions.", "",
          "| Class | Pixel value (semantic PNG) and COCO `category_id` | YOLO class index | Binary PNG folder | Objects in this export |",
          "|---|---|---|---|---|",
          "| background | 0 | none | none | none |"]
    for i, c in enumerate(classes):
        n = sum(1 for a in anns for o in a["objects"] if o["class_id"] == c["id"])
        L.append(f"| {c['name']} | {c['id']} | {i} | `{_folder_name(c)}` | {n} |")
    L += ["", f"- Semantic segmentation models: **{max_id + 1} output channels** (background plus the highest class id, {max_id}).",
          f"- Mask R-CNN / Detectron2 / MMDetection / YOLO: **{n_cls} classes** (background is not counted).",
          "- YOLO numbers classes from 0 in the order of the table; every other format uses the class id."]
    unused = [c["name"] for c in classes if c["id"] not in used]
    if unused:
        L.append(f"- No objects of class {' or '.join(unused)} in this export. The model still gets an output for "
                 "it, but cannot learn it from these files.")
    L.append("")

    # --- per format
    for f in ORDER:
        if f not in formats:
            continue
        base = root / f
        if f == "semantic_png":
            d = base / first if first else base
            L += ["## `semantic_png/`: semantic segmentation", "",
                  "Per split folder: `images/` (copies of the images), `masks/<image name>.png`, `classes.txt`.", "",
                  "```python", "from pathlib import Path", "import numpy as np", "from PIL import Image", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere',
                  f'root = export / "{_p(d.relative_to(root))}"',
                  'for img_path in sorted((root / "images").iterdir()):',
                  '    image = np.array(Image.open(img_path).convert("RGB"))',
                  '    mask = np.array(Image.open(root / "masks" / (img_path.stem + ".png")))  # H x W, uint8, value = class id',
                  "```", "",
                  "- Open the mask as it is. The PNG has a colour palette so you can look at it, but the stored "
                  "value is the class id; `.convert(\"RGB\")` would turn ids into colours.",
                  "- **Read the mask with Pillow, not OpenCV.** `cv2.imread` applies the palette whatever flag it is "
                  "given and returns colours, not class ids, without an error. If your loader must use OpenCV, "
                  "convert once: `Image.open(p)` then `Image.fromarray(np.array(im)).save(p)` writes a plain grey PNG.",
                  "- Where two objects overlap, the one labelled later wins.", ""]
        elif f == "binary_png":
            d = base / first if first else base
            c0 = classes[0] if classes else {"id": 1, "name": "1"}
            L += ["## `binary_png/`: one 0/255 mask per class", "",
                  "Per split folder: `images/`, and `masks/<class folder>/<image name>.png` for every class "
                  "(an all-black mask when the image has none of that class).", "",
                  "```python", "from pathlib import Path", "import numpy as np", "from PIL import Image", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere',
                  f'root = export / "{_p(d.relative_to(root))}"',
                  f'mask = np.array(Image.open(root / "masks" / "{_folder_name(c0)}" / "{stem}.png")) > 0  # bool H x W',
                  "```", ""]
        elif f == "instance_png":
            d = base / first if first else base
            L += ["## `instance_png/`: one id per object", "",
                  "Per split folder: `images/`, `instances/<image name>.png` (16-bit, 0 = background, "
                  "1..n = objects) and `instances/<image name>.json` (object id → class).", "",
                  "```python", "import json", "from pathlib import Path", "import numpy as np", "from PIL import Image", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere',
                  f'root = export / "{_p(d.relative_to(root))}"',
                  f'ids = np.array(Image.open(root / "instances" / "{stem}.png"))  # uint16',
                  f'table = json.loads((root / "instances" / "{stem}.json").read_text())',
                  'masks = {t["id"]: (ids == t["id"], t["class_id"]) for t in table}',
                  "```", "",
                  "- Read it with Pillow, OpenCV (`cv2.IMREAD_UNCHANGED`) or tifffile; many image viewers show a 16-bit PNG as black.",
                  ""]
        elif f == "coco":
            dirs = _split_dirs(base, splits)
            L += ["## `coco/`: COCO instance segmentation", "",
                  "Per split folder: `annotations.json` and `images/`. "
                  + ("Masks are stored as **RLE** (holes are kept)." if seg == "rle" else
                     f"Masks are stored as **polygons** (simplified to within {tol:g} px; holes are filled)."), "",
                  "pycocotools:", "", "```python", "from pathlib import Path", "from pycocotools.coco import COCO", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere',
                  f'coco = COCO(str(export / "{_p((dirs[0][1] / "annotations.json").relative_to(root))}"))',
                  'for img in coco.dataset["images"]:',
                  '    anns = coco.loadAnns(coco.getAnnIds(imgIds=img["id"]))',
                  '    masks = [coco.annToMask(a) for a in anns]  # one H x W 0/1 array per object',
                  "```", "", "Detectron2:", "", "```python",
                  "from pathlib import Path", "from detectron2.data.datasets import register_coco_instances", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere']
            for s, p in dirs:
                q = _p(p.relative_to(root))
                L.append(f'register_coco_instances("sl_{s}", {{}}, str(export / "{q}/annotations.json"), str(export / "{q}/images"))')
            L += [f"# cfg.MODEL.ROI_HEADS.NUM_CLASSES = {n_cls}"]
            if seg == "rle":
                L.append('# cfg.INPUT.MASK_FORMAT = "bitmask"   # needed because the masks are RLE, not polygons')
            L += ["```", "",
                  f"MMDetection: set `metainfo=dict(classes={tuple(c['name'] for c in classes)!r})`, "
                  "`ann_file='annotations.json'` and `data_prefix=dict(img='images/')` with `data_root` = the split folder, "
                  f"and `num_classes={n_cls}` in the heads.", ""]
        elif f == "yolo_seg":
            L += ["## `yolo_seg/`: Ultralytics YOLO segmentation", "",
                  "`images/<split>/`, `labels/<split>/<image name>.txt` (one line per region: class index, then "
                  f"x y pairs scaled to 0–1; polygons simplified to within {tol:g} px, holes filled) and `data.yaml`.", "",
                  "```python", "from pathlib import Path", "from ultralytics import YOLO", "",
                  'export = Path(".")  # this export folder (the one that holds this README); put its path here to run from elsewhere',
                  'data = (export / "yolo_seg" / "data.yaml").resolve()  # the full path, see below',
                  f'YOLO("yolo11n-seg.pt").train(data=str(data), imgsz={_imgsz(anns)}, epochs=100)',
                  "```", "", "or on the command line, with the full path of `data.yaml`:", "", "```bash",
                  f'yolo segment train data="/full/path/to/yolo_seg/data.yaml" model=yolo11n-seg.pt imgsz={_imgsz(anns)} epochs=100',
                  "```", "",
                  "- Give `data.yaml` by its full path. The file has no `path:` line, so that the export can be moved; "
                  "the image folders are then looked for next to `data.yaml`, and that needs its full path.",
                  f"- `imgsz={_imgsz(anns)}` is the largest image side rounded up to a multiple of 32.",
                  "- A defect in several separate pieces becomes several lines (one per piece), all with the same class."]
            if "" in splits:
                L.append("- `data.yaml` points `val` at the training images, because no validation split was made; the "
                         "validation scores YOLO prints are then scores on its own training data.")
            L.append("")
        elif f == "labelme":
            d = base / first if first else base
            L += ["## `labelme/`: LabelMe / X-AnyLabeling", "",
                  "Each image sits next to its `.json`. Open the folder to review or edit the labels:", "",
                  "```bash"] + [f'labelme "{_p(p.relative_to(root))}"' for _, p in _split_dirs(base, splits)] + ["```", "",
                  "(typed in this export folder)", "",
                  "In X-AnyLabeling: *File → Open Dir* and pick the same folder.", ""]

    # --- settings and pitfalls
    L += ["## Export settings", "",
          f"- Annotation set: `{set_name}`" + ("; only images marked done" if opts.get("only_done") else ""),
          f"- Validation fraction: {float(opts.get('val_fraction', 0)):g} (seed {int(opts.get('seed', 0))})",
          f"- COCO masks: {seg}; polygon tolerance: {tol:g} px",
          "- `export.json` in this folder has the same information for scripts.", "",
          "## Things that often go wrong", "",
          "- **Never save masks as JPEG.** Compression changes the pixel values, so class ids are lost. Keep PNG.",
          "- **Class numbers differ between formats** (see the table above): YOLO starts at 0, the others use the class id and keep 0 for background.",
          "- **Polygon formats fill holes** (COCO with polygons, YOLO, LabelMe). Use semantic PNG, instance PNG or COCO with RLE when holes matter.",
          "- **Resize masks with nearest-neighbour**, never bilinear: interpolation invents class ids that do not exist.",
          "- **Image names**: the masks and label files use the image name without its extension, so two images that differ only in extension would collide.",
          ""]
    return "\n".join(L)


def write(project, set_name: str, formats: list[str], splits: dict, opts: dict, root: Path) -> Path:
    path = root / "README.md"
    path.write_text(build(project, set_name, formats, splits, opts, root), encoding="utf-8")
    return path

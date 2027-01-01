"""Project storage: plain files in one folder, easy to inspect and to version.

    project/
      project.json                  classes, annotation sets
      images/                       the images to label (png, jpg, bmp, tif)
      gt/<stem>.png                 optional reference masks (pixel value = class id), used only for IoU in the stats
      annotations/<set>/<stem>.json one file per image and annotation set
      models/<name>/                fine-tuned decoders
      exports/                      written by the exporters

An *annotation set* is one labelling pass over the images. The comparison in the
stats panel is between sets, e.g. ``manual`` (polygon/brush only) and ``assist``
(click/box with SAM 2) over the same images.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import masks as M

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGE_FORMATS = ("PNG", "JPEG", "BMP", "TIFF")  # the only decoders a project file is given to
DEFAULT_COLORS = ["#ff4d4f", "#36cfc9", "#ffc53d", "#9254de", "#73d13d", "#ff7a45", "#40a9ff", "#f759ab", "#bae637"]


def _lab(hex_color: str) -> tuple[float, float, float]:
    """sRGB '#rrggbb' -> CIE L*a*b* (D65): distances in this space follow how different colours look."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in (int(hex_color[k:k + 2], 16) / 255 for k in (1, 3, 5))]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def colour_difference(a: str, b: str) -> float:
    """CIE76 delta E between two '#rrggbb' colours (about 2: just visible; over 20: clearly different)."""
    return sum((p - q) ** 2 for p, q in zip(_lab(a), _lab(b))) ** 0.5


MIN_COLOUR_DIFFERENCE = 22.0   # the nine default colours are all at least this far apart


def _extra_colors() -> list[str]:
    """More class colours after the nine above: hues a golden angle apart in three lightness levels,
    kept only when at least as far from every colour already in the list as the defaults are from each
    other, and light enough to see on the dark page."""
    import colorsys
    kept, out = list(DEFAULT_COLORS), []
    for i in range(20000):
        h = (0.07 + i * 0.381966) % 1.0
        light, sat = ((0.60, 0.80), (0.48, 0.75), (0.74, 0.70))[(i // 7) % 3]
        c = "#%02x%02x%02x" % tuple(round(v * 255) for v in colorsys.hls_to_rgb(h, light, sat))
        if _lab(c)[0] < 45 or min(colour_difference(c, k) for k in kept) < MIN_COLOUR_DIFFERENCE:
            continue
        kept.append(c)
        out.append(c)
    return out


PALETTE = DEFAULT_COLORS + _extra_colors()


def free_color(used) -> str:
    """The first palette colour no class has yet; past the palette, colours repeat."""
    taken = {u.lower() for u in used}
    for c in PALETTE:
        if c not in taken:
            return c
    return PALETTE[len(taken) % len(PALETTE)]
MANUAL_TOOLS = {"polygon", "brush"}
ASSIST_TOOLS = {"click", "box"}
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}")
_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}")
# Names Windows does not allow as a file or folder name, with or without an extension
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def safe_name(name: str) -> str:
    """Validate a set / model name that becomes a folder name (the same rules on every system)."""
    if (not isinstance(name, str) or not _NAME_RE.fullmatch(name) or name.endswith((".", " ")) or ".." in name
            or name.split(".")[0].strip().lower() in _RESERVED):
        raise ValueError(f"invalid name: {name!r} (letters, digits, space, _ . - ; at most 64 characters; "
                         "not a name the system reserves, such as con or nul)")
    return name


def _seconds(v) -> float:
    """A time in seconds from the page: a finite number of at least 0 (anything else counts as 0)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return min(v, 1e7) if math.isfinite(v) and v > 0 else 0.0


EXIF_ORIENTATION = 0x0112


def orientation(im: Image.Image) -> int:
    """EXIF orientation tag (1 = as stored). Browsers apply it when they show a JPEG, so we must too."""
    try:
        return int(im.getexif().get(EXIF_ORIENTATION, 1) or 1)
    except Exception:
        return 1


class DamagedImage(ValueError):
    """A listed image whose pixels cannot be read (cut short, damaged). Its text is the reason alone."""

    def __init__(self, name: str, why: str):
        super().__init__(why)
        self.name = name


def unreadable_why(e: Exception) -> str:
    """Why an image file could not be opened, in a few words and without its path (the name is shown beside it)."""
    if isinstance(e, UnidentifiedImageError):
        return "not a PNG, JPEG, BMP or TIFF image"
    if isinstance(e, Image.DecompressionBombError):
        return "too large to open safely"
    return (str(e) or type(e).__name__).replace("\\\\", "\\")[:120]


def open_image(path):
    """Open a project image with the decoders of IMAGE_EXTS only (a camera's multi-picture .jpg opens as JPEG), so a
    file of another format under one of those names is refused instead of handed to its decoder."""
    return Image.open(path, formats=IMAGE_FORMATS)


def load_image(path: Path) -> np.ndarray:
    """Any supported image -> uint8 RGB, turned upright as its EXIF tag says.

    16-bit and float images are stretched to their own min/max.
    """
    with open_image(path) as im:
        if orientation(im) != 1:
            im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float64)
            lo, hi = float(arr.min()), float(arr.max())
            arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
            gray = arr.round().astype(np.uint8)
            return np.stack([gray] * 3, axis=-1)
        return np.asarray(im.convert("RGB"))


def image_size_of(path: Path) -> tuple[int, int]:
    """(width, height) as shown, i.e. after the EXIF rotation."""
    with open_image(path) as im:
        w, h = im.size
        return (h, w) if orientation(im) in (5, 6, 7, 8) else (w, h)


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        for sub in ("images", "annotations", "models", "exports"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "project.json"
        self.backup_path = self.root / "project.json.bak"  # last good copy, used if project.json cannot be read
        self.problems: list[str] = []  # files that could not be read, for the page to show once
        if self.meta_path.exists() or self.backup_path.exists():
            self.meta = self._load_meta()
        else:
            self.meta = {
                "version": 1,
                "classes": [{"id": 1, "name": "defect", "color": DEFAULT_COLORS[0]}],
                "sets": ["manual", "assist"],
            }
            self._save_meta()
        for s in self.meta["sets"]:
            try:
                (self.root / "annotations" / s).mkdir(exist_ok=True)
            except OSError as e:  # a name the system cannot create: report it, the other sets still open
                self.problems.append(f"the folder of annotation set {s!r} cannot be made ({e.strerror or e})")
        self._unreadable: dict[str, str] = {}  # image -> why it could not be opened
        self._damaged: dict[str, tuple[tuple[float, int], str]] = {}  # image -> (mtime, why): its header reads, its pixels do not
        self._size_cache: dict[str, tuple[int, int, float]] = {}
        self._names_cache: tuple[int, list[str], frozenset[str]] | None = None  # (folder mtime, ordered, set)
        self._count_cache: dict[Path, tuple[int, int, bool]] = {}  # annotation file -> (mtime_ns, objects, done)

    # ---- metadata -------------------------------------------------------------------------
    def _save_meta(self) -> None:
        _write_json(self.meta_path, self.meta)
        _write_json(self.backup_path, self.meta)

    def _load_meta(self) -> dict:
        """project.json, or its backup when it is missing or damaged (the damaged file is kept)."""
        try:
            return _check_meta(_read_json(self.meta_path))
        except FileNotFoundError:
            why = "it is missing"
        except (ValueError, KeyError, TypeError) as e:
            why = f"it is damaged ({e})"
        try:
            meta = _check_meta(_read_json(self.backup_path))
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(f"{self.meta_path} cannot be read: {why}, and there is no usable backup "
                             f"({self.backup_path.name}). Fix or remove the file; a new project.json starts "
                             "with one class and the sets manual and assist.") from None
        kept = self._set_aside(self.meta_path) if self.meta_path.exists() else None
        self.problems.append(f"project.json could not be read ({why}); the last good copy was used"
                             + (f" and the damaged file was kept as {kept.name}" if kept else "") + ".")
        self.meta = meta
        self._save_meta()
        return meta

    def _set_aside(self, path: Path) -> Path:
        """Rename an unreadable file to <name>.corrupt-<time> next to it, so it is kept but no longer read."""
        dst = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%d_%H%M%S')}")
        try:
            path.replace(dst)
            return dst
        except OSError:
            return path

    def _read_ann(self, path: Path) -> dict | None:
        """An annotation file, or None if there is none. A damaged one (cut short by a crash or a power
        failure) is set aside and reported, and the image starts empty in that set, so one bad file
        does not stop the whole project from opening."""
        try:
            return _read_json(path)
        except FileNotFoundError:
            return None
        except ValueError as e:
            with self.lock:
                if not path.exists():  # another thread set it aside meanwhile
                    return None
                kept = self._set_aside(path)
                self.problems.append(f"The labels of {path.stem} in set {path.parent.name} could not be read ({e.__class__.__name__}) "
                                     f"and that image starts empty there; the damaged file was kept as {kept.name}.")
            return None

    @property
    def classes(self) -> list[dict]:
        return self.meta["classes"]

    @property
    def sets(self) -> list[str]:
        return self.meta["sets"]

    def set_classes(self, classes: list[dict]) -> None:
        out, seen = [], set()
        given = {str(c.get("color", "")).lower() for c in classes if re.fullmatch(r"#[0-9a-fA-F]{6}", str(c.get("color", "")))}
        for i, c in enumerate(classes):
            cid = int(c["id"])
            if not 1 <= cid <= 255 or cid in seen:
                raise ValueError("class ids must be unique integers in 1..255 (0 is background)")
            seen.add(cid)
            name = str(c.get("name", "")).strip()[:40] or f"class{cid}"
            color = str(c.get("color", ""))
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                color = free_color(given)    # a new class gets a colour no other class has
                given.add(color)
            out.append({"id": cid, "name": name, "color": color})
        if not out:
            raise ValueError("at least one class is required")
        with self.lock:
            self.meta["classes"] = out
            self._save_meta()

    def add_set(self, name: str) -> None:
        name = safe_name(name)
        with self.lock:
            if name not in self.meta["sets"]:
                (self.root / "annotations" / name).mkdir(exist_ok=True)  # first: a name that fails is not kept
                self.meta["sets"].append(name)
                self._save_meta()

    def check_set(self, name: str) -> str:
        if name not in self.meta["sets"]:
            raise ValueError(f"unknown annotation set: {name!r}")
        return name

    # ---- images ---------------------------------------------------------------------------
    def image_names(self) -> list[str]:
        """Image files in natural order. The listing is reused until the folder changes."""
        folder = self.root / "images"
        mtime = folder.stat().st_mtime_ns
        cache = self._names_cache  # read once: another thread may reset it
        if cache is None or cache[0] != mtime:
            paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            # labels and reference masks are stored by file stem, so a.png and a.jpg would share them:
            # the file that was there first is used, the later ones are listed in skipped_images()
            first: dict[str, Path] = {}
            for p in sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.name)):
                first.setdefault(p.stem.lower(), p)
            keep = sorted((p.name for p in first.values()), key=_natural_key)
            skipped = sorted((p.name for p in paths if first[p.stem.lower()] is not p), key=_natural_key)
            cache = self._names_cache = (mtime, keep, frozenset(keep), skipped)
        return list(cache[1])

    def unreadable_images(self) -> dict[str, str]:
        """Files in images/ that could not be opened at the last summary(), with the reason."""
        names = set(self.image_names())
        return {n: why for n, why in self._unreadable.items() if n in names}

    def skipped_images(self) -> list[str]:
        """Files in images/ left out because another file has the same name without extension."""
        self.image_names()
        cache = self._names_cache
        return list(cache[3]) if cache else []

    def image_path(self, name: str) -> Path:
        """Path of a listed image. Only names returned by image_names() are accepted."""
        self.image_names()
        cache = self._names_cache  # read once: an upload in another thread may reset it
        if cache is None:
            self.image_names()
            cache = self._names_cache
        if cache is None or name not in cache[2]:
            raise ValueError(f"unknown image: {name!r}")
        return self.root / "images" / name

    def image_size(self, name: str) -> tuple[int, int]:
        """(width, height)."""
        path = self.image_path(name)
        st = path.stat()
        mtime = st.st_mtime
        bad = self._damaged.get(name)
        if bad and bad[0] == (st.st_mtime, st.st_size):  # until the file is replaced: unreadable, left out everywhere
            raise DamagedImage(name, bad[1])
        hit = self._size_cache.get(name)
        if hit and hit[2] == mtime:
            return hit[0], hit[1]
        w, h = image_size_of(path)
        self._size_cache[name] = (w, h, mtime)
        return w, h

    def load_image(self, name: str) -> np.ndarray:
        path = self.image_path(name)
        try:
            return load_image(path)
        except Exception as e:  # a file cut short (an interrupted copy): its size reads, its pixels do not
            st = path.stat()
            why = "damaged: " + unreadable_why(e)
            self._damaged[name] = ((st.st_mtime, st.st_size), why)
            raise DamagedImage(name, why) from e

    def add_image(self, name: str, data: bytes) -> str:
        name = Path(name).name
        stem, ext = Path(name).stem, Path(name).suffix.lower()
        stem = re.sub(r"[^A-Za-z0-9_.\-]+", "_", stem).strip("._") or "image"
        if ext not in IMAGE_EXTS:
            raise ValueError(f"unsupported image type: {ext or '(none)'}")
        with self.lock:
            taken = {Path(n).stem.lower() for n in self.image_names()}  # a.png and A.png are one file on Windows and macOS
            final, k = stem, 1
            while final.lower() in taken:  # stems must be unique: annotations are keyed by stem
                k += 1
                final = f"{stem}_{k}"
            target = self.root / "images" / f"{final}{ext}"
            target.write_bytes(data)
            self._names_cache = None
            try:
                with open_image(target) as im:
                    im.verify()
            except Exception as exc:
                target.unlink(missing_ok=True)
                self._names_cache = None
                raise ValueError(f"not a readable image: {name}") from exc
        return target.name

    def gt_path(self, name: str) -> Path | None:
        p = self.root / "gt" / (Path(name).stem + ".png")
        return p if p.exists() else None

    def load_gt(self, name: str) -> np.ndarray | None:
        p = self.gt_path(name)
        if p is None:
            return None
        with Image.open(p, formats=("PNG",)) as im:
            return np.asarray(im.convert("L") if im.mode not in ("L", "P", "I;16", "I") else im).astype(np.int32)

    # ---- annotations ----------------------------------------------------------------------
    def ann_path(self, set_name: str, name: str) -> Path:
        self.check_set(set_name)
        self.image_path(name)
        return self.root / "annotations" / set_name / (Path(name).stem + ".json")

    def load_ann(self, set_name: str, name: str) -> dict:
        p = self.ann_path(set_name, name)
        w, h = self.image_size(name)
        ann = self._read_ann(p) or {"objects": [], "done": False, "time_s": 0.0}
        objs = ann.get("objects") if isinstance(ann.get("objects"), list) else []
        ann.update({"image": name, "width": w, "height": h, "done": bool(ann.get("done")),
                    "time_s": _seconds(ann.get("time_s")), "objects": [_clean_obj(o) for o in objs if _clean_obj(o)]})
        return ann

    def save_ann(self, set_name: str, name: str, objects: list[dict], done: bool, add_time_s: float = 0.0) -> dict:
        """Replace the objects of one image. Area and box are recomputed here, never trusted from the client."""
        p = self.ann_path(set_name, name)
        w, h = self.image_size(name)
        class_ids = {c["id"] for c in self.classes}
        with self.lock:  # objects already on disk with the same mask keep their area and box (no re-decoding)
            known = {o["id"]: o for o in (self._read_ann(p) or {}).get("objects", []) if "id" in o}
        clean = []
        for o in objects:
            rle = {"size": [int(v) for v in o["rle"]["size"]], "counts": [int(v) for v in o["rle"]["counts"]]}
            if rle["size"] != [h, w]:
                raise ValueError("mask size does not match the image")
            if sum(rle["counts"]) != h * w or any(c < 0 for c in rle["counts"]):
                raise ValueError("malformed mask")
            old = known.get(str(o.get("id")))
            if old is not None and old.get("rle") == rle and "area" in old and "bbox" in old:
                area, bbox = int(old["area"]), old["bbox"]
            else:
                mask = M.rle_decode(rle)
                area = int(mask.sum())
                bbox = M.bbox_xywh(mask) if area else None
            if not area:
                continue
            cid = int(o["class_id"])
            if cid not in class_ids:
                raise ValueError(f"unknown class id: {cid}")
            tool = str(o.get("tool", "polygon"))
            if tool not in MANUAL_TOOLS | ASSIST_TOOLS:
                raise ValueError(f"unknown tool: {tool!r}")
            clean.append({
                "id": str(o.get("id") or f"o{int(time.time() * 1000)}_{len(clean)}")[:40],
                "class_id": cid,
                "tool": tool,
                "model": str(o.get("model", ""))[:64] if tool in ASSIST_TOOLS else "",
                "time_s": round(_seconds(o.get("time_s")), 3),
                "clicks": max(0, min(int(o.get("clicks", 0)), 10**6)),
                "area": area,
                "bbox": bbox,
                "rle": rle,
            })
        with self.lock:
            prev = self._read_ann(p) or {}
            ann = {
                "image": name, "width": w, "height": h,
                "done": bool(done),
                "time_s": round(_seconds(prev.get("time_s")) + _seconds(add_time_s), 3),
                "objects": clean,
            }
            _write_json(p, ann)
        return ann

    def add_time(self, set_name: str, name: str, seconds: float) -> None:
        """Add to the image's clock without touching (or re-checking) its objects."""
        p = self.ann_path(set_name, name)
        try:
            w, h = self.image_size(name)
        except DamagedImage:  # open in the page when it turned out to be damaged: no time is kept for it
            return
        with self.lock:
            ann = self._read_ann(p) or {"objects": [], "done": False, "time_s": 0.0}
            ann.update(image=name, width=w, height=h,
                       time_s=round(_seconds(ann.get("time_s")) + _seconds(seconds), 3))
            _write_json(p, ann)

    def summary(self) -> list[dict]:
        """Per image: size, and per set the number of objects and the done flag."""
        out = []
        for name in self.image_names():
            try:
                w, h = self.image_size(name)
            except Exception as e:  # noqa: BLE001  a damaged file, or one too large to open safely: list it apart
                self._unreadable[name] = unreadable_why(e)
                continue
            self._unreadable.pop(name, None)
            per_set = {}
            for s in self.sets:
                n, done = self._counts(self.root / "annotations" / s / (Path(name).stem + ".json"))
                per_set[s] = {"n": n, "done": done}
            out.append({"name": name, "width": w, "height": h, "sets": per_set, "gt": self.gt_path(name) is not None})
        return out

    def _counts(self, path: Path) -> tuple[int, bool]:
        """(objects, done) of one annotation file; re-read only when the file has changed."""
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            return 0, False
        hit = self._count_cache.get(path)
        if hit is None or hit[0] != mtime:
            a = self._read_ann(path)
            if a is None:
                return 0, False
            hit = self._count_cache[path] = (mtime, len(a.get("objects", [])), bool(a.get("done")))
        return hit[1], hit[2]

    def labelled(self, set_name: str, done_only: bool = False, include_empty_done: bool = False) -> list[dict]:
        """Annotations of the images in the set that have at least one object.

        With ``include_empty_done`` also the images marked done with no object: for a defect
        model these clean images are the negative examples.
        """
        out = []
        for name in self.image_names():
            try:
                self.image_size(name)
            except Exception as e:  # noqa: BLE001  not an image, damaged or too large: left out, as in summary()
                self._unreadable[name] = unreadable_why(e)
                continue
            ann = self.load_ann(set_name, name)
            keep = bool(ann["objects"]) or (include_empty_done and ann["done"])
            if keep and (ann["done"] or not done_only):
                out.append(ann)
        return out

    # ---- removing things (moved to removed/, never deleted) ---------------------------------
    def _park(self, src: Path, kind: str) -> Path:
        """Move a file or folder into removed/<kind>/, keeping it recoverable."""
        dst_dir = self.root / "removed" / kind
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        if dst.exists():
            dst = dst_dir / f"{src.stem}_{time.strftime('%Y%m%d_%H%M%S')}{src.suffix}"
        src.rename(dst)  # a rename, never copy-then-delete: a file in use fails here and stays where it was
        return dst

    def class_usage(self, class_id: int) -> int:
        n = 0
        for s in self.sets:
            for f in (self.root / "annotations" / s).glob("*.json"):
                n += sum(1 for o in (self._read_ann(f) or {}).get("objects", []) if o.get("class_id") == class_id)
        return n

    def remove_class(self, class_id: int) -> None:
        with self.lock:
            if len(self.classes) <= 1:
                raise ValueError("a project needs at least one class")
            if not any(c["id"] == class_id for c in self.classes):
                raise ValueError(f"unknown class id: {class_id}")
            used = self.class_usage(class_id)
            if used:
                raise ValueError(f"class {class_id} is used by {used} object{'s' if used != 1 else ''}; "
                                 "change or delete those objects first")
            self.meta["classes"] = [c for c in self.classes if c["id"] != class_id]
            self._save_meta()

    def remove_set(self, name: str) -> Path:
        with self.lock:
            self.check_set(name)
            if len(self.sets) <= 1:
                raise ValueError("a project needs at least one annotation set")
            folder = self.root / "annotations" / name
            dst = self._park(folder, "annotations") if folder.exists() else folder  # first: may fail, then nothing changed
            self.meta["sets"] = [s for s in self.sets if s != name]
            self._save_meta()
            return dst

    def remove_image(self, name: str) -> Path:
        """Move the image, its annotations in every set and its reference mask to removed/."""
        with self.lock:
            path = self.image_path(name)
            stem = Path(name).stem
            dst = self._park(path, "images")  # first: if the file is in use this fails and nothing has moved
            self._names_cache = None
            self._size_cache.pop(name, None)
            for s in self.sets:
                a = self.root / "annotations" / s / f"{stem}.json"
                if a.exists():
                    self._park(a, f"annotations/{s}")
            g = self.gt_path(name)
            if g is not None:
                self._park(g, "gt")
            return dst

    def remove_model(self, name: str) -> Path:
        with self.lock:
            d = self.model_dir(name)
            if not d.exists():
                raise ValueError(f"unknown model: {name!r}")
            by_ckpt = self.meta.get("model_by_checkpoint") or {}
            if self.meta.get("model") == name or name in by_ckpt.values():
                if self.meta.get("model") == name:
                    self.meta.pop("model")
                for k in [k for k, v in by_ckpt.items() if v == name]:
                    del by_ckpt[k]
                self._save_meta()
            return self._park(d, "models")

    # ---- models ---------------------------------------------------------------------------
    def model_names(self) -> list[str]:
        d = self.root / "models"
        return sorted(p.name for p in d.iterdir() if (p / "decoder.pt").exists())

    def model_base(self, name: str) -> str | None:
        """File name of the SAM 2 checkpoint a fine-tuned model was trained from, if recorded."""
        try:
            return json.loads((self.model_dir(name) / "meta.json").read_text(encoding="utf-8")).get("base_checkpoint")
        except (OSError, ValueError):
            return None

    def model_dir(self, name: str) -> Path:
        return self.root / "models" / safe_name(name)


def semantic_map(ann: dict) -> np.ndarray:
    """uint8 (H, W) class-id map; later objects are drawn over earlier ones."""
    out = np.zeros((ann["height"], ann["width"]), dtype=np.uint8)
    for o in ann["objects"]:
        out[M.rle_decode(o["rle"])] = o["class_id"]
    return out


def _write_json(path: Path, obj) -> None:
    """Write to a temporary file, push it to the disk, then swap it in. Without the flush to disk, a
    crash or power failure right after a save can leave the new name pointing at a file of zeros."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _read_json(path: Path) -> dict:
    """A JSON object from a file; ValueError if the file is not one (empty, cut short, zeros, ...)."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def _check_meta(meta: dict) -> dict:
    """project.json as read: classes and sets are checked here, because a project folder may come from
    someone else and every class name and colour is shown in the page."""
    if not (isinstance(meta.get("classes"), list) and meta["classes"] and isinstance(meta.get("sets"), list) and meta["sets"]):
        raise ValueError("no classes or no annotation sets")
    classes, given = [], {str(c.get("color", "")).lower() for c in meta["classes"] if isinstance(c, dict)
                          and _COLOR_RE.fullmatch(str(c.get("color", "")))}
    for c in meta["classes"]:
        if not isinstance(c, dict):
            raise ValueError("a class is not an object")
        cid = int(c["id"])
        if not 1 <= cid <= 255 or any(k["id"] == cid for k in classes):
            raise ValueError("class ids must be unique integers in 1..255")
        color = str(c.get("color", ""))
        if not _COLOR_RE.fullmatch(color):
            color = free_color(given)
            given.add(color)
        classes.append({"id": cid, "name": str(c.get("name", "")).strip()[:40] or f"class{cid}", "color": color})
    sets = []
    for s in meta["sets"]:
        try:
            if safe_name(s) not in sets:
                sets.append(s)
        except ValueError:
            pass
    if not sets:
        raise ValueError("no usable annotation set name")
    return dict(meta, classes=classes, sets=sets)


def _clean_obj(o) -> dict | None:
    """One object of an annotation file as the page gets it: known fields with checked types, or None."""
    if not isinstance(o, dict) or not isinstance(o.get("rle"), dict):
        return None
    try:
        tool = str(o.get("tool", "polygon"))
        return dict(o, id=str(o.get("id", ""))[:40], class_id=int(o["class_id"]),
                    tool=tool if tool in MANUAL_TOOLS | ASSIST_TOOLS else "polygon",
                    model=str(o.get("model", ""))[:64], time_s=_seconds(o.get("time_s")),
                    clicks=max(0, min(int(o.get("clicks", 0)), 10**6)))
    except (KeyError, TypeError, ValueError):
        return None


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

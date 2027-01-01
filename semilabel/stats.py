"""Timing and quality numbers per annotation set, and a like-for-like comparison of two sets.

Two clocks are kept and both are reported, because they answer different questions:

* ``time_s`` of an object: from the first input on that object to accepting it.
* ``time_s`` of an image: all active time with the image open (looking, deciding,
  redoing, deleting). Time with the tab hidden or with no input for a few seconds is
  not counted; that rule is the same for every tool.

Quality is the mean IoU over classes against the reference mask in ``gt/`` when one exists.
"""
from __future__ import annotations

import csv
import io
import json

import numpy as np

from .store import ASSIST_TOOLS, Project, semantic_map


def class_miou(pred: np.ndarray, gt: np.ndarray) -> float | None:
    ious = []
    for c in np.union1d(np.unique(pred), np.unique(gt)):
        if c == 0:
            continue
        a, b = pred == c, gt == c
        ious.append(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())
    return float(np.mean(ious)) if ious else None


def _image_rows(project: Project, set_name: str) -> list[dict]:
    rows = []
    for ann in project.labelled(set_name, include_empty_done=True):  # clean images take time too
        gt = project.load_gt(ann["image"])
        iou = None
        if gt is not None and gt.shape == (ann["height"], ann["width"]):
            iou = class_miou(semantic_map(ann), gt)
        rows.append({"image": ann["image"], "done": ann["done"], "time_s": ann["time_s"], "objects": ann["objects"], "iou": iou})
    return rows


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _aggregate(rows: list[dict]) -> dict:
    objs = [o for r in rows for o in r["objects"]]
    total = float(sum(r["time_s"] for r in rows))
    by_tool = {}
    for tool in sorted({o["tool"] for o in objs}):
        sel = [o for o in objs if o["tool"] == tool]
        by_tool[tool] = {"objects": len(sel), "s_per_object": _mean(o["time_s"] for o in sel),
                         "clicks_per_object": _mean(o["clicks"] for o in sel)}
    return {
        "images": len(rows),
        "images_done": sum(1 for r in rows if r["done"]),
        "objects": len(objs),
        "time_s": total,
        "s_per_image": total / len(rows) if rows else None,
        "s_per_object": total / len(objs) if objs else None,          # all active time / objects
        "s_per_object_drawing": _mean(o["time_s"] for o in objs),     # first input -> accept
        "clicks_per_object": _mean(o["clicks"] for o in objs),
        "assisted_share": (sum(1 for o in objs if o["tool"] in ASSIST_TOOLS) / len(objs)) if objs else None,
        "iou": _mean(r["iou"] for r in rows),
        "by_tool": by_tool,
    }


def compute(project: Project, a: str | None = None, b: str | None = None) -> dict:
    per_set = {s: _image_rows(project, s) for s in project.sets}
    out = {"sets": {s: _aggregate(rows) for s, rows in per_set.items()}, "compare": None}
    a = a if a in per_set else (project.sets[0] if project.sets else None)
    b = b if b in per_set else (project.sets[1] if len(project.sets) > 1 else None)
    if a and b and a != b:
        common = {r["image"] for r in per_set[a]} & {r["image"] for r in per_set[b]}
        ra = _aggregate([r for r in per_set[a] if r["image"] in common])
        rb = _aggregate([r for r in per_set[b] if r["image"] in common])
        speedup = ra["time_s"] / rb["time_s"] if common and rb["time_s"] > 0 and ra["time_s"] > 0 else None
        out["compare"] = {"a": a, "b": b, "images": len(common), "stats_a": ra, "stats_b": rb, "speedup": speedup,
                          "seen_a": _seen_in_training(project, [r for r in per_set[a] if r["image"] in common]),
                          "seen_b": _seen_in_training(project, [r for r in per_set[b] if r["image"] in common])}
    return out


def _seen_in_training(project: Project, rows: list[dict]) -> int:
    """How many of these images were labelled with a fine-tuned model that was trained on that same image.

    A model answers more easily on images it was trained on, so a comparison on such images flatters it.
    Models saved before training images were recorded are not counted.
    """
    trained: dict[str, set[str]] = {}

    def images_of(model: str) -> set[str]:
        if model not in trained:
            try:
                meta = json.loads((project.model_dir(model) / "meta.json").read_text(encoding="utf-8"))
                trained[model] = set(meta.get("image_names", []))
            except (OSError, ValueError):
                trained[model] = set()
        return trained[model]

    return sum(any(o["model"] and o["model"] != "zero-shot" and r["image"] in images_of(o["model"]) for o in r["objects"])
               for r in rows)


def objects_csv(project: Project) -> str:
    """One row per object, for your own analysis."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["set", "image", "object_id", "class_id", "tool", "model", "time_s", "clicks", "area_px",
                "image_time_s", "image_done", "image_iou_vs_reference"])
    for s in project.sets:
        for r in _image_rows(project, s):
            for o in r["objects"]:
                w.writerow([s, r["image"], o["id"], o["class_id"], o["tool"], o["model"], o["time_s"], o["clicks"],
                            o["area"], r["time_s"], int(r["done"]), "" if r["iou"] is None else round(r["iou"], 4)])
    return buf.getvalue()

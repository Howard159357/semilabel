"""Click benchmark with a simulated annotator: how many clicks does a model need per object?

Needs reference masks in <project>/gt. The simulated annotator always clicks the
innermost point of the object first, then the innermost point of the largest remaining
error: a fixed rule, so stock and fine-tuned decoders are compared on identical terms.
It measures the model, not a person: human time is what the UI's stats panel records.

    semilabel-bench PROJECT --train-from-gt 8          # fine-tune on 8 images' reference masks, test on the rest
    semilabel-bench PROJECT --model my-ft --set assist # test an existing fine-tuned model on images its set did not label
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from . import masks as M
from .engine import ZERO_SHOT, Engine, find_checkpoint
from .finetune import FinetuneConfig, error_click, finetune, first_click, save_decoder
from .store import Project

MAX_CLICKS = 10


def gt_objects(project: Project, name: str, min_area: int = 30, whole: bool = False) -> list[tuple[int, np.ndarray]]:
    """Reference objects of one image as (class id, mask).

    By default every connected region is an object. With ``whole`` all pixels of a class in the
    image are one object, the right reading when an image shows a single defect whose mask is
    in several pieces (a smear, a broken scratch) and an annotator would label it as one object.
    """
    gt = project.load_gt(name)
    out = []
    if gt is not None:
        for c in np.unique(gt):
            if c == 0:
                continue
            if whole:
                if (gt == c).sum() >= min_area:
                    out.append((int(c), gt == c))
            else:
                out += [(int(c), m) for m in M.components(gt == c, min_area)]
    return out


def click_curve(engine: Engine, key: str, loader, target: np.ndarray, model: str, max_clicks: int = MAX_CLICKS,
                focus: bool = True) -> list[float]:
    """IoU after 1, 2, ... clicks on one object."""
    points, ious = [list(first_click(target, None))], []
    for _ in range(max_clicks):
        pred = engine.predict(key, loader, points, model=model, focus=focus)["mask"]
        ious.append(M.iou(pred, target))
        points.append(list(error_click(target, pred, None)))
    return ious


def clicks_to(ious: list[float], threshold: float) -> int:
    """Number of clicks to reach the IoU threshold (the cap when it is never reached)."""
    for i, v in enumerate(ious, start=1):
        if v >= threshold:
            return i
    return len(ious)


def evaluate(engine: Engine, project: Project, images: list[str], models: list[str], focus: bool = True,
             whole: bool = False) -> list[dict]:
    rows = []
    for name in images:
        key = f"bench:{name}"
        for cls, target in gt_objects(project, name, whole=whole):
            for model in models:
                ious = click_curve(engine, key, lambda n=name: project.load_image(n), target, model, focus=focus)
                rows.append({"image": name, "class_id": cls, "area_px": int(target.sum()), "model": model,
                             **{f"iou@{k}": round(ious[k - 1], 4) for k in (1, 2, 3, 5)},
                             "clicks_to_80": clicks_to(ious, 0.80), "clicks_to_90": clicks_to(ious, 0.90),
                             "reached_90": int(max(ious) >= 0.90)})
    return rows


def summarise(rows: list[dict], models: list[str]) -> list[dict]:
    out = []
    for model in models:
        sel = [r for r in rows if r["model"] == model]
        if not sel:
            continue
        out.append({"model": model, "objects": len(sel),
                    **{k: float(np.mean([r[k] for r in sel])) for k in
                       ("iou@1", "iou@2", "iou@3", "iou@5", "clicks_to_80", "clicks_to_90", "reached_90")}})
    return out


def format_table(summary: list[dict]) -> str:
    head = f"{'model':<22}{'objects':>8}{'IoU@1':>8}{'IoU@2':>8}{'IoU@3':>8}{'IoU@5':>8}{'clicks→0.80':>13}{'clicks→0.90':>13}{'reach 0.90':>12}"
    lines = [head, "-" * len(head)]
    for s in summary:
        lines.append(f"{s['model']:<22}{s['objects']:>8}{s['iou@1']:>8.3f}{s['iou@2']:>8.3f}{s['iou@3']:>8.3f}{s['iou@5']:>8.3f}"
                     f"{s['clicks_to_80']:>13.2f}{s['clicks_to_90']:>13.2f}{100 * s['reached_90']:>11.0f}%")
    return "\n".join(lines)


def warn_if_server_running(device: str | None, port: int = 8765) -> None:
    """Two programs each holding SAM 2 on a small GPU can exhaust it; say so before loading."""
    if device == "cpu":
        return
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            pass
    except OSError:
        return
    print(f"warning: something is listening on port {port}, probably a SemiLabel server. Both programs load "
          "SAM 2 on the GPU; on a small GPU (4 GB) stop the server first, or run this with --device cpu.",
          flush=True)


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):  # output sent to a file on a legacy code page: no error on a dash or an arrow
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Simulated-click benchmark: stock vs fine-tuned SAM 2 decoder.")
    ap.add_argument("project")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--train-from-gt", type=int, default=0, metavar="N",
                    help="fine-tune on the reference masks of the first N images and test on the others")
    ap.add_argument("--model", default=None, help="existing fine-tuned model in the project to test")
    ap.add_argument("--set", default="assist", help="with --model: images labelled in this set are excluded from the test")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-as", default=None, help="with --train-from-gt: also store the decoder in the project under this name")
    ap.add_argument("--no-focus", action="store_true", help="switch off the zoomed second pass on small objects")
    ap.add_argument("--no-crops", action="store_true", help="with --train-from-gt: train on whole images only")
    ap.add_argument("--whole-masks", action="store_true",
                    help="one object per image and class (all its pixels) instead of one per connected region")
    ap.add_argument("--out", default=None, help="CSV with one row per object and model")
    a = ap.parse_args(argv)

    project = Project(a.project)
    names = [n for n in project.image_names() if project.gt_path(n)]
    if not names:
        raise SystemExit("this project has no reference masks in gt/")
    warn_if_server_running(a.device)
    engine = Engine(find_checkpoint(a.checkpoint), a.config, a.device)
    models = [ZERO_SHOT]
    if a.train_from_gt:
        train, test = names[: a.train_from_gt], names[a.train_from_gt:]
        samples = [(project.load_image(n), [m for _, m in gt_objects(project, n, whole=a.whole_masks)]) for n in train]
        t0 = time.time()
        decoder, info = finetune(engine, samples, FinetuneConfig(steps=a.steps, lr=a.lr, seed=a.seed, crops_per_object=0 if a.no_crops else 2),
                                 on_progress=lambda s, n, loss, iou: print(f"\rfine-tuning {s}/{n}  loss {loss:.3f}", end="", flush=True))
        print(f"\nfine-tuned on {info['images']} images / {info['objects']} objects in {time.time() - t0:.0f} s")
        name = a.save_as or f"ft-{len(train)}img"
        engine.add_decoder(name, decoder)
        if a.save_as:
            info.update(image_names=[train[i] for i in info.pop("used")], source="reference masks (semilabel-bench --train-from-gt)")
            save_decoder(project, name, decoder, info)
        models.append(name)
    elif a.model:
        engine.load_decoder(a.model, project.model_dir(a.model) / "decoder.pt")
        used = {ann["image"] for ann in project.labelled(a.set)}
        test = [n for n in names if n not in used]
        models.append(a.model)
    else:
        test = names
    if not test:
        raise SystemExit("no held-out images with reference masks are left to test on")
    rows = evaluate(engine, project, test, models, focus=not a.no_focus, whole=a.whole_masks)
    summary = summarise(rows, models)
    print(f"\n{len(test)} held-out images, clicks capped at {MAX_CLICKS}, focus {'off' if a.no_focus else 'on'}\n" + format_table(summary))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

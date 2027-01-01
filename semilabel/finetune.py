"""Few-shot fine-tuning of the SAM 2 mask decoder on the user's own labels.

Only the mask decoder (about 4 M parameters) is trained; the image encoder and prompt
encoder stay frozen. Image features are therefore computed once per image (and per flip)
and every training step is a decoder pass, so a run on a handful of images takes a few minutes
on one GPU instead of the hour that encoder fine-tuning needs.

Training imitates the annotator: a first click inside the object (or a loose box), then up
to two corrective clicks placed on the largest error of the current prediction.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from . import masks as M
from .engine import explain_error, gpu_failure, trim_memory, ZERO_SHOT, Engine, focus_window
from .store import Project


class NothingToTrain(ValueError):
    """The set has no object left to train on: its labels are gone, or none of its images can be read."""


@dataclass
class FinetuneConfig:
    steps: int = 400
    lr: float = 1e-4
    weight_decay: float = 1e-4
    objects_per_step: int = 8
    max_corrections: int = 2      # corrective clicks after the first prompt
    box_fraction: float = 0.25    # share of steps that start from a box instead of a click
    flips: bool = True            # also train on horizontal / vertical flips
    flip_views: int = 4           # how many of the 4 flips of each whole image are read (1, 2 or 4)
    crops_per_object: int = 2     # zoomed-in training views per small object (0 = whole images only)
    max_crops: int = 240          # cap on zoomed-in views, sampled over the objects (keeps memory and time bounded)
    max_images: int = 60          # cap on whole images (each is read 4 times with flips)
    gpu_variants: int = 96        # up to this many image reads stay on the GPU; beyond, features wait on the CPU in fp16
    seed: int = 0
    memory_retries: int = 3       # steps done again, with half the objects, after the GPU ran out of memory (0: stop at once)


def error_click(gt: np.ndarray, pred: np.ndarray, rng: np.random.Generator | None) -> tuple[float, float, int]:
    """Next corrective click (x, y, label): centre of the largest wrong region.

    label 1 = "this belongs to the object" (missed area), 0 = "this does not" (spill).
    With no error left, another click inside the object is returned.
    """
    fn, fp = gt & ~pred, pred & ~gt
    best, best_area, label = None, 0, 1
    for region, lab in ((fn, 1), (fp, 0)):
        if not region.any():
            continue
        comp, n = ndimage.label(region)
        sizes = ndimage.sum_labels(region, comp, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes))
        if sizes[k] > best_area:
            best, best_area, label = comp == k + 1, sizes[k], lab
    if best is None:
        return first_click(gt, rng)
    ys, xs = np.nonzero(best)
    y0, x0 = ys.min(), xs.min()
    crop = best[y0:ys.max() + 1, x0:xs.max() + 1]
    x, y = M.inner_point(crop, rng)
    return x + x0, y + y0, label


def jitter_box(mask: np.ndarray, rng: np.random.Generator, amount: float = 0.1) -> list[float]:
    x, y, w, h = M.bbox_xywh(mask)
    H, W = mask.shape
    d = rng.uniform(-amount, amount, size=4) * np.array([w, h, w, h]) + rng.uniform(-1, 1, size=4)
    x0, y0 = np.clip(x + d[0], 0, W - 1), np.clip(y + d[1], 0, H - 1)
    x1, y1 = np.clip(x + w + d[2], x0 + 1, W), np.clip(y + h + d[3], y0 + 1, H)
    return [float(x0), float(y0), float(x1), float(y1)]


def seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Focal + Dice per mask. logits, target: (B, C, H, W) -> (B, C)."""
    prob = torch.sigmoid(logits)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = prob * target + (1 - prob) * (1 - target)
    focal = (ce * (1 - p_t) ** 2).mean(dim=(2, 3))
    inter = (prob * target).sum(dim=(2, 3))
    dice = 1 - (2 * inter + 1) / (prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1)
    return 20.0 * focal + dice


def true_iou(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = logits > 0
    tgt = target > 0.5
    inter = (pred & tgt).sum(dim=(2, 3)).float()
    union = (pred | tgt).sum(dim=(2, 3)).float()
    return inter / union.clamp(min=1)



def default_objects_per_step(device) -> int:
    """Objects per training step: 8, or 2 on a GPU that shares its memory with the CPU or has under 6 GB.

    On an NVIDIA Jetson Orin Nano (8 GB for CPU and GPU together) a step with 8 or 4 objects runs out
    of memory even with the tiny checkpoint; 2 works with tiny and small. On a 4 GB card (GTX 1050 Ti)
    the measured peak with 8 objects (3.0 GB tiny, 4.0 GB large, CUDA included) leaves too little room.
    """
    if getattr(device, "type", device) != "cuda":
        return 8
    from .envcheck import objects_per_step  # the same rule the system check reports
    try:
        props = torch.cuda.get_device_properties(device)
        return objects_per_step(getattr(props, "total_memory", 0) / 2**20, bool(getattr(props, "is_integrated", False)))
    except Exception:  # noqa: BLE001 - no answer from the driver: keep the default
        return 8


def seed_torch(seed: int, device) -> None:
    """Seed the generator of the device that trains, and only that one.

    ``torch.manual_seed`` also seeds every GPU once CUDA is in use. After a GPU failure, with the
    work moved to the CPU, that call into the broken driver fails (or hangs), and so would a CPU run.
    """
    torch.random.default_generator.manual_seed(seed)
    if getattr(device, "type", device) == "cuda":
        torch.cuda.manual_seed(seed)


def cpu_config(cfg: FinetuneConfig) -> FinetuneConfig:
    """Fewer training views on the CPU, where reading them is most of the time (about 85 % of a 50-step run on a
    4-core laptop): two flips of each image instead of four and one close-up per object instead of two."""
    cfg.flip_views, cfg.crops_per_object = min(cfg.flip_views, 2), min(cfg.crops_per_object, 1)
    return cfg


def leave_gpu_alone(opt, device) -> None:
    """Every optimizer step asks PyTorch whether a GPU is there (to warn about CUDA graph capture), and with a
    CUDA build that opens the graphics driver. On the CPU the question has no use, so it is not asked.
    (A CUDA build still counts the GPUs once, inside backward(): only the CPU build never does.)"""
    if getattr(device, "type", device) != "cpu":
        return
    for check in ("_accelerator_graph_capture_health_check", "_cuda_graph_capture_health_check"):
        if hasattr(opt, check):
            setattr(opt, check, lambda: None)


def finetune(engine: Engine, samples: list[tuple[np.ndarray, list[np.ndarray]]], cfg: FinetuneConfig,
             on_progress=None, stop: threading.Event | None = None, on_reading=None,
             keys: list[str] | None = None) -> tuple[torch.nn.Module, dict]:
    """Train a copy of the stock decoder on (image RGB uint8, [object masks]) samples.
    ``keys``: the engine's cache keys of the images, so an image already read while labelling is not read again."""
    samples = [(img, [m for m in ms if m.any()]) for img, ms in samples]
    used = [i for i, (_, ms) in enumerate(samples) if ms]  # indices into the samples given, for the record
    samples = [samples[i] for i in used]
    keys = [keys[i] for i in used] if keys else None
    if not samples:
        raise ValueError("no labelled objects to train on")
    rng = np.random.default_rng(cfg.seed)
    seed_torch(cfg.seed, engine.device)
    if len(samples) > cfg.max_images:
        pick = sorted(int(i) for i in rng.choice(len(samples), cfg.max_images, replace=False))
        samples, used = [samples[i] for i in pick], [used[i] for i in pick]
        keys = [keys[i] for i in pick] if keys else None

    flip_set = [(False, False), (True, False), (False, True), (True, True)][:max(1, cfg.flip_views)] if cfg.flips else [(False, False)]
    n_obj = sum(len(ms) for _, ms in samples)
    crop_jobs = [(i, j) for i, (_, ms) in enumerate(samples) for j in range(len(ms)) for _ in range(cfg.crops_per_object)]
    if len(crop_jobs) > cfg.max_crops:
        crop_jobs = [crop_jobs[k] for k in sorted(rng.choice(len(crop_jobs), cfg.max_crops, replace=False))]
    on_gpu = len(samples) * len(flip_set) + len(crop_jobs) <= cfg.gpu_variants
    dev = engine.device

    def keep(feats):  # where the features wait between steps
        if on_gpu:
            return feats
        return {"image_embed": feats["image_embed"].to("cpu", torch.float16),
                "high_res_feats": [t.to("cpu", torch.float16) for t in feats["high_res_feats"]]}

    def use(feats):
        if on_gpu:
            return feats
        return {"image_embed": feats["image_embed"].to(dev, torch.float32),
                "high_res_feats": [t.to(dev, torch.float32) for t in feats["high_res_feats"]]}

    variants = []  # (features, (h, w), [masks])
    to_read, n_read = len(samples) * len(flip_set) + len(crop_jobs), 0

    def reading():  # called before each view is read, so a stuck read shows which one
        nonlocal n_read
        n_read += 1
        if on_reading is not None:
            on_reading(n_read, to_read)

    for k, (img, ms) in enumerate(samples):
        for fh, fv in flip_set:
            def flip(a):
                a = a[:, ::-1] if fh else a
                return np.ascontiguousarray(a[::-1] if fv else a)
            reading()
            if keys and not fh and not fv:  # the image as it is: from the labelling cache when it is there
                feats, hw = engine.embed(keys[k], image=img)
            else:
                feats, hw = engine.embed_array(flip(img))
            variants.append((keep(feats), hw, ms, (fh, fv)))
            if stop is not None and stop.is_set():
                raise InterruptedError("cancelled")
    n_global = len(variants)
    for i, j in crop_jobs:  # crops around small objects, as engine.predict(focus=True) makes them
        if stop is not None and stop.is_set():
            raise InterruptedError("cancelled")
        reading()
        img, ms = samples[i]
        m = ms[j]
        x, y, w, h = M.bbox_xywh(m)
        jit = rng.uniform(-0.15, 0.15, size=2) * max(w, h)
        win = focus_window((x + jit[0], y + jit[1], x + w + jit[0], y + h + jit[1]), m.shape,
                           scale=float(rng.uniform(2.5, 4.0)))
        if win is None:
            continue
        wx0, wy0, wx1, wy1 = win
        inside = [o[wy0:wy1, wx0:wx1] for o in ms if o is m or o[wy0:wy1, wx0:wx1].sum() == o.sum()]
        inside = [o for o in inside if o.any()]
        fh, fv = bool(rng.integers(2)) and cfg.flips, bool(rng.integers(2)) and cfg.flips

        def flip(a):
            a = a[:, ::-1] if fh else a
            return np.ascontiguousarray(a[::-1] if fv else a)
        if inside:
            feats, hw = engine.embed_array(flip(img[wy0:wy1, wx0:wx1]))
            variants.append((keep(feats), hw, [flip(o) for o in inside], (False, False)))
    n_crops = len(variants) - n_global

    decoder = engine.new_decoder()
    decoder.train()
    opt = torch.optim.AdamW(decoder.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    leave_gpu_alone(opt, engine.device)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    ema_loss, ema_iou = None, None

    ops, recovered, step = cfg.objects_per_step, [], 1
    while step <= cfg.steps:
        if stop is not None and stop.is_set():
            raise InterruptedError("cancelled")
        try:
            if n_crops and rng.random() < 0.5:  # half the steps on whole images, half on crops
                feats, hw, ms, flips = variants[n_global + int(rng.integers(n_crops))]
            else:
                feats, hw, ms, flips = variants[int(rng.integers(n_global))]
            feats = use(feats)
            pick = rng.permutation(len(ms))[: ops]
            gts = [_flip(ms[i], *flips) for i in pick]
            target = torch.from_numpy(np.stack(gts)).to(dev).float()[:, None]
            use_box = rng.random() < cfg.box_fraction
            with engine.lock:
                if use_box:
                    boxes = torch.tensor([jitter_box(g, rng) for g in gts])
                    points: list[list[tuple[float, float, int]]] = [[] for _ in gts]
                    low, ious = engine.decode(feats, hw, decoder, boxes=boxes, multimask=False)
                else:
                    boxes = None
                    points = [[first_click(g, rng)] for g in gts]
                    coords = torch.tensor([[q[:2] for q in p] for p in points])
                    labels = torch.tensor([[q[2] for q in p] for p in points])
                    low, ious = engine.decode(feats, hw, decoder, coords, labels, multimask=True)
                up = engine.upscale(low, hw)
                tgt = target.expand(-1, up.shape[1], -1, -1)
                per = seg_loss(up, tgt)                                   # (B, C)
                actual = true_iou(up.detach(), tgt)
                best = per.argmin(dim=1)
                rows = torch.arange(len(gts), device=dev)
                loss = per[rows, best].mean() + torch.nn.functional.mse_loss(ious, actual)
                first_iou = actual[rows, best].mean().item()
                chosen = low[rows, best][:, None]
                n_rounds = 1
                for _ in range(int(rng.integers(0, cfg.max_corrections + 1))):
                    pred = (engine.upscale(chosen.detach(), hw)[:, 0] > 0).cpu().numpy()
                    for b, g in enumerate(gts):
                        points[b].append(error_click(g, pred[b], rng))
                    coords = torch.tensor([[q[:2] for q in p] for p in points])
                    labels = torch.tensor([[q[2] for q in p] for p in points])
                    prev = torch.clamp(chosen.detach(), -32.0, 32.0)
                    low, ious = engine.decode(feats, hw, decoder, coords, labels, boxes, prev, multimask=False)
                    up = engine.upscale(low, hw)
                    loss = loss + seg_loss(up, target).mean() + torch.nn.functional.mse_loss(ious, true_iou(up.detach(), target))
                    chosen = low
                    n_rounds += 1
                loss = loss / n_rounds
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
                opt.step()
                sched.step()
        except RuntimeError as exc:
            # out of GPU memory in the middle of a run: on a GPU that shares its memory with the CPU (Jetson) it
            # depends on what else holds memory at that moment. Free what the step held, halve the objects per
            # step and do the step again, a few times at most; the result says so.
            if dev.type != "cuda" or gpu_failure(exc) != "oom" or len(recovered) >= cfg.memory_retries:
                raise
            again = True
        else:
            again = False
        if again:  # outside the except block: there the error still holds the step's tensors
            recovered.append({"step": step, "objects_per_step": ops})
            feats = target = low = ious = up = tgt = per = actual = loss = chosen = prev = boxes = coords = labels = None
            opt.zero_grad(set_to_none=True)
            trim_memory()
            with engine.lock:
                torch.cuda.empty_cache()
            ops = max(1, ops // 2)
            print(f"fine-tuning: the GPU ran out of memory at step {step}; trying that step again with "
                  f"{ops} object{'s' if ops > 1 else ''} per step", flush=True)
            continue
        lv = loss.item()
        ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
        if not use_box:
            ema_iou = first_iou if ema_iou is None else 0.95 * ema_iou + 0.05 * first_iou
        if on_progress is not None:
            on_progress(step, cfg.steps, ema_loss, ema_iou)
        step += 1

    decoder.eval()
    info = {"images": len(samples), "objects": n_obj, "crops": n_crops, "final_loss": ema_loss, "used": used,
            "train_iou_first_click": ema_iou, **asdict(cfg)}
    if recovered:  # where the GPU ran out of memory and with how many objects per step it went on
        info["memory_retries"] = recovered
        info["objects_per_step_end"] = ops
    return decoder, info


def _flip(a: np.ndarray, fh: bool, fv: bool) -> np.ndarray:
    a = a[:, ::-1] if fh else a
    return np.ascontiguousarray(a[::-1] if fv else a)


def first_click(mask: np.ndarray, rng: np.random.Generator | None) -> tuple[float, float, int]:
    """A click inside the object: random (interior-weighted) with ``rng``, else the innermost pixel."""
    ys, xs = np.nonzero(mask)
    x0, y0 = int(xs.min()), int(ys.min())
    x, y = M.inner_point(mask[y0:ys.max() + 1, x0:xs.max() + 1], rng)
    return x + x0, y + y0, 1


def project_samples(project: Project, set_name: str, images: list[str] | None = None) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """(image, [object masks]) for the labelled images of a set (optionally restricted to ``images``)."""
    out = []
    for ann in project.labelled(set_name):
        if images is not None and ann["image"] not in images:
            continue
        out.append((project.load_image(ann["image"]), [M.rle_decode(o["rle"]) for o in ann["objects"]]))
    return out


def save_decoder(project: Project, name: str, decoder: torch.nn.Module, info: dict) -> Path:
    d = project.model_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "decoder.pt.tmp"  # written in full, then swapped in: stopping SemiLabel here leaves no half file
    torch.save(decoder.state_dict(), tmp)
    # meta.json first: a model is listed once decoder.pt exists, and without its base_checkpoint it would be
    # loaded onto whichever checkpoint is in use (the decoders have the same shapes), and answer wrongly
    meta = d / "meta.json.tmp"
    meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    meta.replace(d / "meta.json")
    tmp.replace(d / "decoder.pt")
    return d


def release_gpu_cache(engine, failed: bool = False) -> None:
    """Hand the memory cached during training back to the driver, so that other programs can use it.

    PyTorch keeps freed blocks for reuse; after a run that is about 1-2 GB that nothing here needs.
    Skipped after a GPU failure, where any call into the driver can hang.
    """
    trim_memory()  # glibc keeps freed memory of the training run; give it back (Jetson: shared)
    if failed or getattr(getattr(engine, "device", None), "type", None) != "cuda":
        return
    with engine.lock:
        torch.cuda.empty_cache()


class FinetuneJob:
    """Runs one fine-tuning at a time in a background thread; the UI polls ``status``."""

    def __init__(self, engine: Engine, project: Project):
        self.engine, self.project = engine, project
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.status = {"state": "idle"}

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, set_name: str, name: str, cfg: FinetuneConfig) -> None:
        if self.running():
            raise RuntimeError("a fine-tuning run is already in progress")
        self.project.check_set(set_name)
        d = self.project.model_dir(name)  # validates the name
        if name.lower() == ZERO_SHOT:
            raise ValueError(f"{ZERO_SHOT!r} is the name of the stock decoder; choose another name")
        if name in self.engine.decoders or (d / "decoder.pt").exists():
            raise ValueError(f"a model named {name!r} already exists; choose another name or delete that model first")
        anns = self.project.labelled(set_name)
        if not anns:
            raise ValueError(f"set {set_name!r} has no labelled objects yet")
        if len(anns) > cfg.max_images:  # choose before reading: only the chosen images are decoded
            rng = np.random.default_rng(cfg.seed)
            anns = [anns[i] for i in sorted(int(i) for i in rng.choice(len(anns), cfg.max_images, replace=False))]
        names = [a["image"] for a in anns]
        self.stop.clear()
        n_obj = sum(len(a["objects"]) for a in anns)
        self.status = {"state": "running", "name": name, "set": set_name, "step": 0, "steps": cfg.steps,
                       "images": len(anns), "objects": n_obj, "loss": None, "iou": None, "started": time.time(),
                       "read": 0, "to_read": 0, "moved": time.time()}

        def progress(step, steps, loss, iou):
            self.status.update(step=step, steps=steps, loss=loss, iou=iou, moved=time.time(),
                               elapsed=time.time() - self.status["started"])

        def reading(n, total):
            self.status.update(read=n, to_read=total, moved=time.time())

        def run():
            try:
                read, samples, keys, skipped = [], [], [], []  # in this thread: the request has returned
                for n in names:            # labels may have changed since Start: read them now, names kept in step
                    objs = self.project.load_ann(set_name, n)["objects"]
                    if objs:
                        try:  # the header was readable; a file cut short (a copy that was interrupted) fails here
                            image = self.project.load_image(n)
                        except Exception as exc:  # noqa: BLE001  left out and named, the others still train
                            skipped.append(n)
                            print(f"fine-tuning: {n} left out, it could not be read ({exc})", flush=True)
                            self.status.update(skipped=list(skipped))
                            continue
                        read.append(n)
                        samples.append((image, [M.rle_decode(o["rle"]) for o in objs]))
                        keys.append(f"{n}:{self.project.image_path(n).stat().st_mtime_ns}")  # as App.image_key
                if not samples and skipped:
                    raise NothingToTrain("none of the labelled images could be read (damaged files?): " + ", ".join(skipped[:5]) +
                                     (f" and {len(skipped) - 5} more" if len(skipped) > 5 else ""))
                if not samples:
                    raise NothingToTrain(f"set {set_name!r} has no labelled objects any more")
                if skipped:  # what is trained on, not what was planned
                    self.status.update(images=len(samples), objects=sum(len(m) for _, m in samples))
                decoder, info = finetune(self.engine, samples, cfg, progress, self.stop, reading, keys=keys)
                info.update(set=set_name, base_checkpoint=Path(self.engine.checkpoint).name,
                            seconds=round(time.time() - self.status["started"], 1),
                            created=time.strftime("%Y-%m-%d %H:%M:%S"),
                            image_names=[read[i] for i in info.pop("used")])
                save_decoder(self.project, name, decoder, info)
                self.engine.add_decoder(name, decoder)
                self.status.update(state="done", info=info, elapsed=info["seconds"])
            except InterruptedError:
                self.status.update(state="cancelled")
            except NothingToTrain as exc:  # nothing went wrong in the program: one line, no traceback
                print(f"fine-tuning did not start: {exc}", flush=True)
                self.status.update(state="error", error=str(exc), gpu=None)
            except Exception as exc:  # shown in the UI
                traceback.print_exc()
                self.status.update(state="error", error=explain_error(exc), gpu=gpu_failure(exc))
            finally:
                read = samples = keys = None  # the training images and masks, before memory is handed back
                release_gpu_cache(self.engine, failed=self.status.get("gpu") == "failed")

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def cancel(self) -> None:
        self.stop.set()

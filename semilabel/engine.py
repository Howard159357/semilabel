"""SAM 2 wrapper: one image embedding per image (cached), then every click costs one decoder pass.

The image encoder is never modified. A "model" here is a mask decoder: the stock one
("zero-shot") or a copy fine-tuned on the user's own labels (see finetune.py). Switching
model therefore needs no re-embedding and is instant.
"""
from __future__ import annotations

import contextlib
import copy
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ZERO_SHOT = "zero-shot"
SHARED_GPU_CACHE = 8  # image features kept on a GPU that shares the CPU memory (Jetson)

from .checkpoints import (  # noqa: F401  (also importable from here, as before)
    _CONFIGS, CHECKPOINT_URL, CHECKPOINTS, SIZES, find_checkpoint, guess_config, list_checkpoints, size_rank,
    weight_folders)


def focus_window(bbox, hw, scale: float = 3.0, min_side: int = 256, snap: int = 16):
    """Square crop (x0, y0, x1, y1) around an object box, or None when the object is large enough already.

    SAM 2 answers at 256 x 256 for the whole image, so an object of 20 pixels gets a mask a few
    cells wide. Re-reading a crop ``scale`` times the object's size gives small objects the full
    resolution. Coordinates are snapped so that nearby clicks share one cached crop.
    """
    h, w = hw
    x0, y0, x1, y1 = (float(v) for v in bbox)
    side = max(scale * max(x1 - x0, y1 - y0), float(min_side))
    side = int(-(-side // snap) * snap)
    if side >= 0.75 * min(h, w):
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    wx = int(round((cx - side / 2) / snap) * snap)
    wy = int(round((cy - side / 2) / snap) * snap)
    wx, wy = max(0, min(wx, w - side)), max(0, min(wy, h - side))
    return wx, wy, wx + side, wy + side


def _out_of_memory(msg: str) -> bool:
    """GPU memory exhausted. On an NVIDIA Jetson, where the GPU shares memory with the CPU, this does not
    say "out of memory": the allocation fails in NvMap and PyTorch then stops at an internal NVML check."""
    return ("out of memory" in msg and ("CUDA" in msg or "cuda" in msg)) or "NVML_SUCCESS == r" in msg or "NvMapMemAlloc" in msg or "CUBLAS_STATUS_ALLOC_FAILED" in msg


def gpu_failure(exc: BaseException) -> str | None:
    """"oom" for GPU memory exhausted, "failed" for any other CUDA error, None otherwise."""
    msg = str(exc)
    if _out_of_memory(msg):
        return "oom"
    if "CUDA" in msg or "cuDNN" in msg or "CUBLAS" in msg:
        return "failed"
    return None


def explain_error(exc: BaseException) -> str:
    """A message for the page: GPU failures in plain words, anything else as it is."""
    msg = str(exc)
    if _out_of_memory(msg):
        return ("The GPU ran out of memory. Close other programs that use the GPU (for example a "
                "semilabel-bench run), choose a smaller checkpoint or the CPU in AI settings. "
                "On a GPU that shares its memory with the CPU (NVIDIA Jetson), use the tiny or small checkpoint and close "
                "other programs, browser tabs included; if it still happens, restart the computer and try again.")
    if "CUDA" in msg or "cuDNN" in msg or "CUBLAS" in msg:
        return ("The GPU stopped responding (CUDA error). Switch to the CPU in AI settings, or restart "
                "SemiLabel; if it happens again, update the graphics driver. Details: " + msg.splitlines()[0])
    return msg


def trim_memory() -> None:
    """Collect what was just freed and, on Linux, hand glibc's freed memory back to the system (a Jetson
    shares it with the GPU; after a switch from large to small it otherwise stayed about 1 GB higher)."""
    import gc
    import sys
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


@contextlib.contextmanager
def _cuda_hidden():
    """Make PyTorch report no GPU while a CPU model is built.

    SAM 2 moves its position-encoding caches to the GPU whenever one exists, even for a model meant
    for the CPU. That opens a CUDA context (a few hundred MB) on a GPU the user chose not to use,
    which matters most on a machine whose GPU driver is unstable.
    """
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = real


class Engine:
    def __init__(self, checkpoint: str, config: str | None = None, device: str | None = None, cache_size: int = 64):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.checkpoint = str(checkpoint)
        self.config = config or guess_config(checkpoint)
        # asked only when no device was chosen: the question itself talks to the graphics driver
        # (a hidden GPU counts as available on Windows, hence the count)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"))
        with _cuda_hidden() if self.device.type == "cpu" else contextlib.nullcontext():
            self.model = build_sam2(self.config, self.checkpoint, device=str(self.device))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.predictor = SAM2ImagePredictor(self.model)
        if self.device.type == "cuda" and getattr(torch.cuda.get_device_properties(self.device), "is_integrated", False):
            # a GPU that shares the CPU's memory (Jetson): 64 cached images (about 1 GB) and a fine-tuning run
            # grew the process to 5+ GB of 7.4 and ran out of memory; 8 images is a few seconds of re-reading
            cache_size = min(cache_size, SHARED_GPU_CACHE)
        self.lock = threading.RLock()  # every GPU call goes through this lock
        self.decoders: dict[str, torch.nn.Module] = {ZERO_SHOT: self.model.sam_mask_decoder}
        self._feats: OrderedDict[str, tuple[dict, tuple[int, int]]] = OrderedDict()
        self._cache_size = cache_size
        self._logits: OrderedDict[tuple, torch.Tensor] = OrderedDict()  # prompt -> low-res logits, for refinement
        self._windows: OrderedDict[tuple, tuple] = OrderedDict()        # prompt -> crop used for it
        self._images: OrderedDict[str, np.ndarray] = OrderedDict()      # last few decoded images, for crops

    def close(self) -> None:
        """Drop the cached image features and the model, so that their memory can be handed back even if a
        request still running holds this engine (it then fails, and the page asks again)."""
        with self.lock:
            self._feats.clear()
            self._logits.clear()
            self._windows.clear()
            self._images.clear()
            self.decoders.clear()
            self.predictor = self.model = None

    # ---- decoders -------------------------------------------------------------------------
    def new_decoder(self) -> torch.nn.Module:
        """A trainable copy of the stock decoder."""
        dec = copy.deepcopy(self.decoders[ZERO_SHOT])
        for p in dec.parameters():
            p.requires_grad_(True)
        return dec

    def add_decoder(self, name: str, decoder: torch.nn.Module) -> None:
        decoder.eval()
        for p in decoder.parameters():
            p.requires_grad_(False)
        with self.lock:
            self.decoders[name] = decoder
            self._logits.clear()
            self._windows.clear()

    def load_decoder(self, name: str, path: str | Path) -> None:
        dec = copy.deepcopy(self.decoders[ZERO_SHOT])
        dec.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.add_decoder(name, dec)

    # ---- image features -------------------------------------------------------------------
    def embed(self, key: str, image: np.ndarray | None = None, loader=None) -> tuple[dict, tuple[int, int]]:
        """Features of one image, computed once. ``key`` must change when the pixels change."""
        with self.lock:
            hit = self._feats.get(key)
            if hit is not None:
                self._feats.move_to_end(key)
                return hit
            if image is None:
                image = loader()
            feats, hw = self.embed_array(image)
            self._feats[key] = (feats, hw)
            while len(self._feats) > self._cache_size:
                self._feats.popitem(last=False)
            return feats, hw

    def embed_array(self, image: np.ndarray) -> tuple[dict, tuple[int, int]]:
        """Features of an RGB uint8 array, without caching (used for training-time flips)."""
        with self.lock, torch.inference_mode(False), torch.no_grad():
            if not (image.flags.writeable and image.flags.c_contiguous):
                image = np.array(image)  # PyTorch warns about read-only arrays (e.g. np.asarray of a PIL image)
            self.predictor.set_image(image)
            f = self.predictor._features
            feats = {"image_embed": f["image_embed"].detach().clone(),
                     "high_res_feats": [t.detach().clone() for t in f["high_res_feats"]]}
            hw = tuple(int(v) for v in self.predictor._orig_hw[-1])
            self.predictor.reset_predictor()
            return feats, hw

    def is_cached(self, key: str) -> bool:
        return key in self._feats

    # ---- decoding -------------------------------------------------------------------------
    def decode(self, feats: dict, hw: tuple[int, int], decoder: torch.nn.Module, coords=None, labels=None,
               boxes=None, mask_input=None, multimask: bool = True):
        """One decoder pass for B prompts on one image. Differentiable w.r.t. the decoder.

        coords: (B, N, 2) pixel (x, y); labels: (B, N) 1 = inside, 0 = outside; boxes: (B, 4) xyxy;
        mask_input: (B, 1, 256, 256) logits from a previous pass.
        Returns (low-res logits (B, C, 256, 256), predicted IoU (B, C)).
        """
        tf = self.predictor._transforms
        pts = None
        if coords is not None:
            c = tf.transform_coords(torch.as_tensor(coords, dtype=torch.float, device=self.device), normalize=True, orig_hw=hw)
            pts = (c, torch.as_tensor(labels, dtype=torch.int, device=self.device))
        if boxes is not None:
            b = tf.transform_boxes(torch.as_tensor(boxes, dtype=torch.float, device=self.device), normalize=True, orig_hw=hw)
            b = b.reshape(-1, 2, 2)
            bl = torch.tensor([[2, 3]], dtype=torch.int, device=self.device).repeat(b.size(0), 1)
            pts = (b, bl) if pts is None else (torch.cat([b, pts[0]], dim=1), torch.cat([bl, pts[1]], dim=1))
        if pts is None:
            raise ValueError("a point or a box is required")
        sparse, dense = self.model.sam_prompt_encoder(points=pts, boxes=None, masks=mask_input)
        low_res, ious, _, _ = decoder(
            image_embeddings=feats["image_embed"],
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
            repeat_image=pts[0].shape[0] > 1,
            high_res_features=feats["high_res_feats"],
        )
        return low_res, ious

    @staticmethod
    def upscale(low_res: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(low_res, hw, mode="bilinear", align_corners=False)

    def predict(self, key: str, loader, points: list | None = None, box: list | None = None,
                pick: int | None = None, model: str = ZERO_SHOT, focus: bool = True) -> dict:
        """Mask for one object from clicks [[x, y, label], ...] and/or a box [x0, y0, x1, y1].

        A single click is ambiguous, so the decoder proposes three masks and the one it scores
        highest is returned; ``pick`` selects another candidate. Further clicks refine the
        previous answer for the same object (its logits are fed back in).

        With ``focus`` a small object is decoded a second time on a crop around the first
        answer (see ``focus_window``); the crop's embedding is cached like any other.
        """
        points = [[float(p[0]), float(p[1]), int(p[2])] for p in (points or [])]
        box = [float(v) for v in box] if box else None
        if not points and not box:
            raise ValueError("a point or a box is required")
        with self.lock, torch.inference_mode(False), torch.no_grad():
            decoder = self.decoders.get(model)
            if decoder is None:
                raise ValueError(f"unknown model: {model!r}")
            feats, hw = self.embed(key, loader=lambda: self._image(key, loader))
            out = self._decode_prompt(key, model, decoder, feats, hw, points, box, pick, None)
            out["focus"] = None
            if not focus:
                return out
            prev_key = self._prompt_key(key, model, box, points[:-1], "win")
            win = self._windows.get(prev_key) if len(points) > 1 or (box and points) else None
            if win is None or not all(win[0] <= p[0] < win[2] and win[1] <= p[1] < win[3] for p in points):
                ys, xs = np.nonzero(out["mask"])
                if xs.size == 0:
                    return out
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                for p in points:  # the crop must contain every click
                    x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[0] + 1), max(y1, p[1] + 1)
                if box:
                    x0, y0, x1, y1 = min(x0, box[0]), min(y0, box[1]), max(x1, box[2]), max(y1, box[3])
                win = focus_window((x0, y0, x1, y1), hw)
            if win is None:
                return out
            wx0, wy0, wx1, wy1 = win
            ckey = f"{key}|{wx0},{wy0},{wx1},{wy1}"
            cfeats, chw = self.embed(ckey, loader=lambda: self._image(key, loader)[wy0:wy1, wx0:wx1])
            cpoints = [[p[0] - wx0, p[1] - wy0, p[2]] for p in points]
            cbox = None
            if box:
                cbox = [min(max(box[0] - wx0, 0), chw[1]), min(max(box[1] - wy0, 0), chw[0]),
                        min(max(box[2] - wx0, 0), chw[1]), min(max(box[3] - wy0, 0), chw[0])]
            ref = out["mask"][wy0:wy1, wx0:wx1]
            sub = self._decode_prompt(ckey, model, decoder, cfeats, chw, cpoints, cbox, None, win, ref=ref)
            if sub is None:  # the close-up disagrees with the first answer: keep the first answer
                return out
            sub.update(scores=out["scores"], pick=out["pick"])
            full = np.zeros(hw, dtype=bool)
            full[wy0:wy1, wx0:wx1] = sub["mask"]
            self._windows[self._prompt_key(key, model, box, points, "win")] = win
            while len(self._windows) > 32:
                self._windows.popitem(last=False)
            sub.update(mask=full, focus=list(win))
            return sub

    def _decode_prompt(self, key, model, decoder, feats, hw, points, box, pick, win, ref=None) -> dict | None:
        """One prompt on one (possibly cropped) image; remembers the logits so the next click can refine them.

        ``ref`` is the answer already given for the whole image, cut to this crop. Of the three
        candidates for a single click, the one that matches it best is taken, so the close-up
        sharpens the object that was chosen rather than choosing again; None is returned when the
        close-up does not match it (IoU below 0.5).
        """
        coords = torch.tensor([[p[:2] for p in points]]) if points else None
        labels = torch.tensor([[p[2] for p in points]]) if points else None
        boxes = torch.tensor([box]) if box else None
        ambiguous = len(points) == 1 and box is None
        prev = None
        if len(points) > 1 or (box and points):
            prev = self._logits.get(self._prompt_key(key, model, box, points[:-1], win))
        low_res, ious = self.decode(feats, hw, decoder, coords, labels, boxes, prev, multimask=ambiguous)
        scores = ious[0].float().cpu().tolist()
        idx = int(np.argmax(scores)) if pick is None else int(pick) % len(scores)
        if ref is not None:
            cand = (self.upscale(low_res, hw)[0] > 0)
            r = torch.from_numpy(np.ascontiguousarray(ref)).to(cand.device)
            match = (cand & r).flatten(1).sum(1).float() / (cand | r).flatten(1).sum(1).clamp(min=1).float()
            idx = int(match.argmax())
            if float(match[idx]) < 0.5:
                return None
        chosen = low_res[:, idx:idx + 1]
        self._logits[self._prompt_key(key, model, box, points, win)] = torch.clamp(chosen, -32.0, 32.0)
        while len(self._logits) > 32:
            self._logits.popitem(last=False)
        mask = (self.upscale(chosen, hw)[0, 0] > 0).cpu().numpy()
        return {"mask": mask, "score": scores[idx], "scores": scores, "pick": idx}

    def _image(self, key: str, loader) -> np.ndarray:
        img = self._images.get(key)
        if img is None:
            img = self._images[key] = np.ascontiguousarray(loader())
            while len(self._images) > 4:
                self._images.popitem(last=False)
        return img

    @staticmethod
    def _prompt_key(key, model, box, points, tag=None) -> tuple:
        return (key, model, tuple(box) if box else None, tuple(tuple(p) for p in points), tag)

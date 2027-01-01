"""Local web server for the annotation UI. Standard library only (no web framework).

    semilabel PROJECT_DIR [--checkpoint sam2.1_hiera_large.pt] [--port 8765]

It listens on 127.0.0.1 by default: it is a single-user desktop tool with no login.
"""
from __future__ import annotations

import argparse
import hmac
import io
import json
import mimetypes
import os
import secrets
import socket
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from . import COPYRIGHT, HOMEPAGE, LICENSE_NAME, __version__, envcheck, export as X, gputrial, masks as M, stats
from .store import DamagedImage, Project, open_image, orientation

STATIC = Path(__file__).parent / "static"
MAX_BODY = 256 * 1024 * 1024
BROWSER_MODES = {"L", "RGB", "RGBA", "P", "1"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
GPU_STALL_S = 15  # a SAM 2 call on the GPU running this long has hung (normally well under a second)


def _explain(exc: BaseException) -> str:
    if "torch" not in sys.modules:  # PyTorch never loaded (or broken): nothing of its to explain, and no import to retry
        return str(exc)
    try:
        from .engine import explain_error  # needs torch; without it the message is passed on as it is
    except ImportError:
        return str(exc)
    return explain_error(exc)


def _os_name() -> str:
    """platform.platform() calls Windows 11 "Windows-10" on older Pythons; the build number tells them apart."""
    import platform
    if platform.system() == "Windows":
        build = platform.version().split(".")[-1]
        if build.isdigit():
            return f"Windows {11 if int(build) >= 22000 else 10} (build {build})"
    return platform.platform(terse=True)


# started with --device cpu: the GPU option is closed for this run, in the page and for a request sent directly
CPU_ONLY_HINT = "To use an NVIDIA GPU, start SemiLabel without --device cpu."
CPU_ONLY_REASON = ("SemiLabel was started with --device cpu, which leaves the GPU alone; "
                   "to use an NVIDIA GPU, start it without --device cpu")


class App:
    def __init__(self, project: Project, engine=None, job=None, assist_error: str | None = None):
        self.project, self.engine, self.job = project, engine, job
        self.assist_error = assist_error  # why SAM 2 is not loaded, shown in the page
        # AI settings (dialog "AI settings"): what the user asked for, and where loading stands
        self.want = {"assist": engine is not None, "checkpoint": engine.checkpoint if engine else None,
                     "device": engine.device.type if engine else None}
        self.ai_state = "ready" if engine is not None else "off"  # ready | off | loading | error
        self.config: str | None = None     # --config, kept for reloads
        self.focus_cli: bool | None = None  # --focus / --no-focus; None = on for GPU, off for CPU
        self.other_models: list[dict] = []  # fine-tuned models made from another checkpoint
        self.gpu_failed = False             # a CUDA error happened: do not touch that GPU context again
        self.cpu_only = False               # started with --device cpu: PyTorch is never asked about the GPU
        self._dead: list = []               # engines on a failed GPU, kept so nothing frees their memory
        self._ai_lock = threading.Lock()
        self._gpu_name: str | None = None
        self._gpu_avail: tuple[bool, str] | None = None  # asked once: a CPU model build hides the GPU briefly
        self.env: dict | None = None        # last system check (envcheck.run_check); None = not run yet
        self._env_ckpts: tuple | None = None  # the checkpoint files that check saw
        self.gpu_check: dict | None = None  # its GPU result: {"ok": bool, "reason", "name", ...}; None = not tested
        self.trial: dict | None = None      # the GPU trial on this computer (gputrial), once one applies
        self.notice: str | None = None      # what the last switch decided by itself (a GPU trial that chose the CPU)
        self.loading_note: str | None = None  # what the background switch is doing, when it is not just loading
        self._check_lock = threading.Lock()
        self._gpu_calls: dict[int, float] = {}  # SAM 2 calls on the GPU now running: id -> start time
        self.shown: dict[str, bytes] = {}  # image key -> PNG for images the browser cannot show as stored
        self.model = "zero-shot"
        last = project.meta.get("model")  # the model chosen last time, if it is still there
        if last in self.models():
            self.model = last
        self.focus = True  # second, zoomed-in pass on small objects
        self.exports: dict[str, str] = {}  # id -> zip path
        self.guides: dict[str, str] = {}   # id -> README.md written into an export
        self.thumbs: dict[str, bytes] = {}

    def thumb(self, name: str, size: int = 112) -> bytes:
        key = self.image_key(name)
        data = self.thumbs.get(key)
        if data is None:
            im = Image.fromarray(self.project.load_image(name))
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            data = self.thumbs[key] = buf.getvalue()
        return data

    def models(self) -> list[str]:
        return list(self.engine.decoders) if self.engine else []

    # ---- AI settings: which checkpoint, on which device, or none -----------------------------
    def load_ai(self, checkpoint: str, device: str | None) -> None:
        """Build the engine and its fine-tuned decoders (blocking; called at start and from a thread)."""
        from .engine import ZERO_SHOT, Engine
        from .finetune import FinetuneJob
        print(f"loading SAM 2 from {checkpoint} on {device or 'the default device'} ...", flush=True)
        engine = Engine(checkpoint, self.config, device)
        others = []
        for name in self.project.model_names():
            if name.lower() == ZERO_SHOT:
                print(f"skipping models/{name}: that name belongs to the stock decoder; rename the folder to use it")
                continue
            base = self.project.model_base(name)
            if base and base != Path(checkpoint).name:  # same shapes, other weights: it would load, and be wrong
                others.append({"name": name, "base": base})
                continue
            try:
                engine.load_decoder(name, self.project.model_dir(name) / "decoder.pt")
            except Exception as exc:  # e.g. trained from a different SAM 2 size
                print(f"skipping fine-tuned model {name!r}: {exc}")
                others.append({"name": name, "base": base or "another checkpoint"})
        self.engine, self.job, self.other_models = engine, FinetuneJob(engine, self.project), others
        self.focus = self.focus_cli if self.focus_cli is not None else engine.device.type != "cpu"
        by_ckpt = self.project.meta.get("model_by_checkpoint") or {}  # the model chosen last with this checkpoint,
        pick = by_ckpt.get(Path(checkpoint).name) or self.project.meta.get("model") or self.model  # else the last one
        self.model = pick if pick in engine.decoders else ZERO_SHOT
        self.want.update(assist=True, checkpoint=checkpoint, device=engine.device.type)
        self.ai_state, self.assist_error = "ready", None
        print(f"SAM 2 ready on {engine.device}; models: {', '.join(engine.decoders)}", flush=True)

    def unload_ai(self) -> None:
        old, self.engine = self.engine, None
        if self.job is not None:
            self.job.stop.set()
        self.job = None
        if old is None:
            return
        if self.gpu_failed and old.device.type == "cuda":
            self._dead.append(old)  # freeing memory on a failed GPU can hang: leave it alone
            return
        on_gpu = old.device.type == "cuda"
        old.close()  # its cached image features and model, even if a late request still holds the engine
        del old
        from .engine import trim_memory
        trim_memory()
        if on_gpu:
            import torch
            torch.cuda.empty_cache()

    def run_check(self, want_gpu: bool, checkpoint: str | None = None, refresh: bool = False) -> dict:
        """Run the system check (seconds: PyTorch, SAM 2 and the GPU are tried in a child process).
        While SAM 2 runs on a GPU that passed, no child process starts: the last results are reused.
        ``refresh``: after a switch, only files, memory and disk are looked at again."""
        with self._check_lock:
            eng = self.engine
            on_gpu = eng is not None and eng.device.type == "cuda" and not self.gpu_failed
            known = self.gpu_check if on_gpu and (self.gpu_check or {}).get("ok") else None
            rep = envcheck.run_check(self.project.root, want_gpu=want_gpu and not self.cpu_only, checkpoint=checkpoint,
                                     gpu_known=known, own_gb=envcheck.process_memory_gb(),
                                     previous=self.env, reuse_probe=refresh, trial=self.trial,
                                     gpu_off_hint=CPU_ONLY_HINT if self.cpu_only else None)
            if self.gpu_failed and not want_gpu:  # what the GPU did in this session, not what it did at start
                for i in rep["items"]:
                    if i["key"] == "gpu" and i["status"] != "fail":
                        rep["fails"] += 1
                        rep["problems"] += i["status"] != "warn"  # a warning was counted already
                        i.update(status="fail", detail="stopped responding in this session; SAM 2 runs on the CPU",
                                 fix="Close SemiLabel and start it again before choosing the GPU.")
            if want_gpu:  # a CPU-only check says nothing new about the GPU
                self.gpu_check = rep["gpu"]
            if refresh and self.env:  # only files, memory and disk were looked at again: the check's own time stands
                rep["seconds"], rep["checked"] = self.env.get("seconds", rep["seconds"]), self.env.get("checked", rep["checked"])
            gputrial.add_item(rep, self.trial)
            self.env = rep
            self._env_ckpts = self._usable_names()
            return rep

    def _usable_names(self) -> tuple[str, ...]:
        """The checkpoint files that can be loaded now (no PyTorch needed): what the system check saw."""
        return tuple(sorted(Path(c).name for c in envcheck.usable_checkpoints(self.want.get("checkpoint"))))

    def trial_before_gpu(self, device: str) -> str:
        """The first switch to the GPU on this computer: the GPU trial runs first (half a minute to a few minutes). Returns the
        device to load on: the CPU when the trial failed (the driver reset, it hung or failed)."""
        rep = dict(self.env or {}, gpu=self.gpu_check, ai=True)
        kept, key = gputrial.needed(rep)
        usable = envcheck.usable_checkpoints(self.want.get("checkpoint"))
        mode = gputrial.pending(kept, key, usable)
        if kept is not None:
            self.trial = kept
        if mode is None:
            if kept and kept.get("status") == "fail":  # chosen in AI settings all the same, after a question
                self.notice = f"the GPU trial of {kept.get('when', '?')} chose the CPU ({kept['reason']}); the GPU is used, as chosen"
            if kept and kept.get("status") == "memory":  # it would run out of memory again
                self.notice = f"{kept['reason']}, so SAM 2 runs on the CPU. {gputrial.memory_fix(kept)}"
                return "cpu"
            return device
        self.loading_note = ("Trying the GPU first: the first time on this computer, half a minute to a few minutes"
                             if mode == "new" else "Trying the larger checkpoints not tried yet on the GPU")
        try:
            trial = gputrial.obtain(rep, usable, known=(kept, key))
        finally:
            self.loading_note = None
        print(f"GPU trial: {gputrial.summary(trial)}" if trial.get("device") else f"note: {trial['reason']}", flush=True)
        if not trial.get("device"):
            return device
        self.trial = trial
        gputrial.add_item(self.env, trial)
        if trial["status"] == "memory":  # even the smallest checkpoint downloaded does not fit: not kept closed
            self.notice = f"{trial['reason']}, so SAM 2 runs on the CPU. {gputrial.memory_fix(trial)}"
            return "cpu"
        if trial["status"] == "fail":
            self.notice = f"{trial['reason']}, so SAM 2 runs on the CPU"
            ai = dict(self.project.meta.get("ai") or {}, device="cpu")
            self.project.meta["ai"] = ai
            self.project._save_meta()
            self.want["device"] = "cpu"
            return "cpu"
        if trial["status"] == "slow":
            self.notice = f"GPU trial: {trial['reason']}; the GPU is used, as chosen"
        return device

    def gpu_call(self):
        """Context for one SAM 2 call: while it runs on the GPU, gpu_stalled_s() can tell how long it has taken."""
        app = self

        class _Call:
            def __enter__(self):
                eng = app.engine
                self.on = eng is not None and eng.device.type == "cuda"
                if self.on:
                    app._gpu_calls[id(self)] = time.time()

            def __exit__(self, *exc):
                app._gpu_calls.pop(id(self), None)
        return _Call()

    def gpu_stalled_s(self) -> float:
        """Seconds the oldest SAM 2 call on the GPU has been running (0 when none is)."""
        starts = list(self._gpu_calls.values())
        return time.time() - min(starts) if starts else 0.0

    def gpu_info(self) -> dict:
        if self.cpu_only:  # asking a CUDA build whether a GPU is there already talks to the graphics driver
            return {"available": False, "reason": CPU_ONLY_REASON}
        broken = [i for i in (self.env or {}).get("items", []) if i["key"] in ("torch", "numpy") and i["status"] == "fail"]
        if broken and self._gpu_avail is None:  # importing a broken PyTorch here would only print its errors again
            return {"available": False, "reason": f"{broken[0]['label']} does not work (system check)"}
        try:
            import torch
        except ImportError:
            return {"available": False, "reason": "PyTorch is not installed"}
        if self._gpu_avail is None:
            hidden = os.environ.get("CUDA_VISIBLE_DEVICES")
            self._gpu_avail = (torch.cuda.is_available() and torch.cuda.device_count() > 0,
                               f"no GPU visible: CUDA_VISIBLE_DEVICES is set to {hidden!r}"
                               if hidden is not None and (torch.cuda.is_available() or hidden.strip() in ("", "-1")) else
                               envcheck.cpu_build_reason() if torch.version.cuda is None
                               else "no NVIDIA GPU or driver found")
        if not self._gpu_avail[0]:
            return {"available": False, "reason": self._gpu_avail[1]}
        if self.gpu_check is not None and not self.gpu_check.get("ok"):
            return {"available": False, "reason": f"{self.gpu_check.get('reason')} (system check)", "tested": True}
        if self._gpu_name is None and not self.gpu_failed:
            try:
                self._gpu_name = torch.cuda.get_device_name(0)
            except Exception:  # noqa: BLE001
                self._gpu_name = "GPU"
        return {"available": True, "name": self._gpu_name or "GPU", "failed": self.gpu_failed,
                "tested": self.gpu_check is not None}

    def settings(self) -> dict:
        try:
            from .checkpoints import list_checkpoints, size_rank  # no PyTorch: it may be the broken part
            ckpts = list_checkpoints(self.want.get("checkpoint"))
        except ImportError:
            ckpts = []
        st = self.job.status if self.job else {}
        saved = self.project.meta.get("ai") or {}  # with AI off: what to offer when it is switched on again
        ckpt = Path(self.want["checkpoint"]).name if self.want.get("checkpoint") else saved.get("checkpoint")
        bad = {Path(c).name: d for c in ckpts for s, d in [envcheck.check_checkpoint(c)] if s == "fail"}  # cut-short downloads
        good = [Path(c).name for c in ckpts if Path(c).name not in bad]
        good_paths = [c for c in ckpts if Path(c).name in good]
        gpu_ok = bool((self.gpu_check or {}).get("ok"))  # a suggestion for the GPU only once it passed its test
        have = self.memory_have_gb()  # none larger than what fine-tunes in the memory free now
        if self.env and self._env_ckpts is not None and tuple(sorted(good)) != self._env_ckpts and self.ai_state != "loading" \
                and st.get("state") != "running":  # a checkpoint was added or removed since the check: look again
            self.run_check(want_gpu=self.engine is not None and self.engine.device.type == "cuda",
                           checkpoint=self.want.get("checkpoint"), refresh=True)
        trial = self.trial if (self.trial or {}).get("device") == "cuda" else None
        suggested = {"cpu": Path(envcheck.recommend(good_paths, None, have)).name if good_paths else None,
                     "cuda": Path(envcheck.recommend(good_paths, self.gpu_check, have, trial)).name if good_paths and gpu_ok else None}
        if ckpt not in good:
            ckpt = good[0] if good else None
        gpu = self.gpu_info()
        device = self.want.get("device") or saved.get("device") or ("cuda" if gpu["available"] else "cpu")
        if device == "cuda" and not gpu["available"]:
            device = "cpu"
        return {"state": self.ai_state, "error": self.assist_error if self.ai_state in ("error", "off") else None,
                "assist": bool(self.want.get("assist")),
                "checkpoint": ckpt,
                "device": device,
                "checkpoints": [{"name": Path(c).name, "mb": round(Path(c).stat().st_size / 2**20), "bad": bad.get(Path(c).name)}
                                for c in sorted(ckpts, key=lambda c: (size_rank(c), Path(c).name))],  # tiny first
                "gpu": gpu, "other_models": self.other_models, "env": self.env, "suggested": suggested,
                "download": {"cpu": envcheck.better_download(good_paths, None, have),   # a better file not downloaded yet
                             "cuda": envcheck.better_download(good_paths, self.gpu_check, have, trial) if gpu_ok else None},
                "trial": dict({k: self.trial.get(k) for k in ("device", "status", "reason", "when", "best")},
                              fix=gputrial.item(self.trial)["fix"] if self.trial.get("device") else "",
                              stopped=next((f"{s['size']}: {s['reason']}" for s in self.trial.get("steps", []) if not s.get("ok")), None),
                              stepped=bool(self.trial.get("steps"))) if self.trial else None,
                "notice": self.notice, "loading_note": self.loading_note if self.ai_state == "loading" else None,
                "gpu_busy_s": round(self.gpu_stalled_s(), 1),
                "training": st.get("state") == "running"}

    @staticmethod
    def memory_have_gb() -> float | None:
        """Memory SemiLabel can use now: what is free plus what it already holds."""
        return envcheck.memory_have_gb()

    def finetune_memory(self) -> dict | None:
        """Before fine-tuning starts: None if the loaded checkpoint fits in the memory free now, else what it needs
        and the largest smaller checkpoint that would fit (the page offers to switch to it)."""
        eng = self.engine
        if eng is None or not getattr(eng, "checkpoint", None):
            return None
        ckpts = envcheck.usable_checkpoints(self.want.get("checkpoint"))
        on_gpu = eng.device.type == "cuda"
        kind = envcheck.memory_kind(dict(self.gpu_check or {}, ok=True) if on_gpu else None)
        adv = envcheck.memory_advice(eng.checkpoint, ckpts, kind, self.memory_have_gb())
        if adv:
            adv.update(fix=envcheck.memory_fix(adv), device="cuda" if on_gpu else "cpu")
        return adv

    def apply_settings(self, assist: bool, checkpoint: str | None, device: str | None) -> dict:
        """Switch AI assist on or off, the checkpoint, or the device; the loading runs in the background."""
        from .checkpoints import list_checkpoints
        if self.cpu_only and device == "cuda":  # before anything is tested: the system check would open the GPU
            raise ValueError(f"the GPU is not used: {CPU_ONLY_REASON}")
        if self.ai_state == "loading":
            raise ValueError("SAM 2 is still loading; wait a moment")
        if self.gpu_stalled_s() > GPU_STALL_S and self.engine is not None and self.engine.device.type == "cuda":
            # a click or an image read on the GPU that never came back: the driver is stuck, and touching that
            # GPU again (freeing its memory, testing it) can hang this switch too
            self.gpu_failed = True
        if self.job is not None and self.job.running():
            stuck = time.time() - self.job.status.get("moved", time.time()) > 60
            if not (self.gpu_failed or stuck):
                raise ValueError("a fine-tuning run is in progress; cancel it or wait until it ends")
            if stuck and self.engine is not None and self.engine.device.type == "cuda":
                # a run on the GPU that stopped moving: the driver may be hung, and any call into it
                # (even freeing memory) would hang the reload too, so treat that GPU as failed
                self.gpu_failed = True
        path = None
        if assist:
            ckpts = list_checkpoints(self.want.get("checkpoint"))
            by_name = {Path(c).name: c for c in ckpts}
            offered = self.settings()  # what the dialog offers: in use, else remembered, else a default
            path = by_name.get(checkpoint) if checkpoint else by_name.get(offered["checkpoint"])
            if path is None:
                raise ValueError(f"no SAM 2 checkpoint named {checkpoint!r} in the weights folder" if checkpoint
                                 else "no SAM 2 checkpoint found; put one in the weights folder (see README)")
            device = device or offered["device"]  # never the GPU just because none was named
            if device not in ("cuda", "cpu"):
                raise ValueError(f"unknown device {device!r}")
            # nothing is switched on before it passed the system check: first use (started with --no-assist or AI
            # off), a check that failed before (perhaps fixed since), or a GPU not tested yet
            gpu_untested = device == "cuda" and self.gpu_check is None and not self.gpu_failed
            if self.env is None or not self.env["ai"] or gpu_untested:
                rep = self.run_check(want_gpu=device == "cuda", checkpoint=path)
                if not rep["ai"]:
                    raise ValueError(f"SAM 2 cannot be switched on: {rep['ai_reason']}")
                if device == "cuda" and not (rep["gpu"] or {}).get("ok"):
                    raise ValueError(f"the GPU is not used: {(rep['gpu'] or {}).get('reason', 'it did not pass the system check')}. "
                                     "Choose the CPU, or fix it and press Check again.")
            st, detail = envcheck.check_checkpoint(path)
            if st == "fail":
                raise ValueError(detail)
            if device == "cuda" and not self.gpu_info()["available"]:
                raise ValueError(f"the GPU cannot be used: {self.gpu_info()['reason']}")
        saved = self.project.meta.get("ai") or {}
        if not assist:  # remember what was in use (it may have come from the command line), to offer it again
            path = self.want.get("checkpoint")
            device = self.want.get("device") or saved.get("device")
        self.project.meta["ai"] = {"assist": bool(assist), "checkpoint": Path(path).name if path else saved.get("checkpoint"),
                                   "device": device}
        self.project._save_meta()  # remembered for the next start
        with self._ai_lock:
            self.ai_state = "loading"
            self.want.update(assist=bool(assist), **({"checkpoint": path, "device": device} if assist else {}))

        def run():
            nonlocal device
            try:
                self.notice = None
                if assist and device == "cuda":
                    device = self.trial_before_gpu(device)
                self.unload_ai()
                if assist:
                    self.load_ai(path, device)
                    eng = self.engine
                    if eng is not None and self.env is not None:  # the mark follows the switch: memory needs differ
                        try:
                            self.run_check(want_gpu=eng.device.type == "cuda", checkpoint=path, refresh=True)
                        except Exception:  # noqa: BLE001 - informational
                            traceback.print_exc()
                else:
                    self.ai_state, self.assist_error = "off", "AI assist is switched off (AI settings)"
            except Exception as exc:  # noqa: BLE001  (shown in the page)
                traceback.print_exc()
                self.engine, self.job = None, None
                from .engine import gpu_failure
                if gpu_failure(exc) == "failed":
                    self.gpu_failed = True
                self.ai_state, self.assist_error = "error", _explain(exc)
        threading.Thread(target=run, daemon=True).start()
        return self.settings()

    def info(self) -> dict:
        p = self.project
        return {"version": __version__, "homepage": HOMEPAGE, "name": p.root.name, "root": str(p.root), "classes": p.classes, "sets": p.sets,
                "images": p.summary(), "skipped": p.skipped_images(), "unreadable": p.unreadable_images(), "problems": list(p.problems), "models": self.models(), "model": self.model, "assist": self.engine is not None,
                "formats": X.FORMATS,
                "device": str(self.engine.device) if self.engine else None,
                "assist_error": self.assist_error,
                "training": bool(self.job and self.job.running()),
                "checkpoint": Path(self.engine.checkpoint).name if self.engine else None,
                "ai_state": self.ai_state, "other_models": self.other_models,
                "env": self.env_summary()}

    def env_summary(self) -> dict | None:
        """The last system check in brief, for the mark in the top bar: None = not run yet."""
        if not self.env:
            return None
        e = self.env
        return {"problems": e["problems"], "fails": e.get("fails", sum(i["status"] == "fail" for i in e["items"])),
                "ai": e["ai"], "checked": e["checked"], "seconds": e["seconds"]}

    def about(self) -> dict:
        """What the About dialog shows: version, licence, links, credits, this project's data terms, and the
        details a bug report needs. Package versions come from the installed metadata, so nothing is imported."""
        import platform
        from importlib import metadata

        def version(*dists):
            for d in dists:
                try:
                    return metadata.version(d)
                except metadata.PackageNotFoundError:
                    pass
            return None
        attribution = self.project.root / "ATTRIBUTION.md"
        return {"version": __version__, "homepage": HOMEPAGE, "license": LICENSE_NAME, "copyright": COPYRIGHT,
                "links": {"docs": HOMEPAGE + "#readme", "issues": HOMEPAGE + "/issues",
                          "license": HOMEPAGE + "/blob/main/LICENSE", "source": HOMEPAGE},
                "attribution": attribution.read_text(encoding="utf-8", errors="replace")[:20000] if attribution.is_file() else None,
                "system": {"semilabel": __version__, "python": platform.python_version(), "os": _os_name(),
                           "torch": version("torch"), "sam2": version("SAM-2", "sam2", "sam-2"),
                           "device": str(self.engine.device) if self.engine else None,
                           "checkpoint": Path(self.engine.checkpoint).name if self.engine else None,
                           "ai": self.ai_state}}

    def image_key(self, name: str) -> str:  # FinetuneJob builds the same key, to reuse what was read while labelling
        return f"{name}:{self.project.image_path(name).stat().st_mtime_ns}"

    def need_engine(self):
        if self.engine is None:
            if self.ai_state == "loading":
                raise ValueError("SAM 2 is loading; the click and box tools are back in a moment")
            raise ValueError(f"SAM 2 is not loaded, so the click and box tools are off: {(self.assist_error or 'AI assist is off').rstrip('.')}. "
                             "AI settings (top bar) switch it on.")
        return self.engine


# The page loads nothing from elsewhere and runs no inline script: a script that got into the page
# through a project file could still not load more code or send data to another site.
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                               "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
TOKEN_COOKIE = "sl_token"


class Handler(BaseHTTPRequestHandler):
    app: App
    token: str | None = None   # set when listening on a non-local address: required on every request
    timeout = 120              # seconds a connection may stay silent (a half-sent request does not hold a thread)
    server_version = "semilabel"
    # Keep connections open: the page sends a request for every mouse move in Click mode, and a
    # new TCP connection each time leaves hundreds of sockets waiting to close, which Windows can
    # run out of ("ERR_NO_BUFFER_SPACE"). Every reply goes through _send with a Content-Length.
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    # ---- plumbing -------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if code >= 400:  # the request body may not have been read: do not reuse this connection
            self.close_connection = True
            self.send_header("Connection", "close")
        extra = {"Cache-Control": "no-store", **SECURITY_HEADERS, **(extra or {})}
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length") from None
        if n < 0:
            raise ValueError("bad Content-Length")
        if n > MAX_BODY:
            raise ValueError("request too large")
        return self.rfile.read(n)

    def _guard(self, fn) -> None:
        try:
            fn()
        except DamagedImage as exc:  # one line, no traceback: the file is listed as unreadable from now on
            print(f"{exc.name} could not be read ({exc}); it is left out until the file is replaced", flush=True)
            self._json({"error": f"{exc.name} cannot be read ({exc}). It is left out until the file is replaced.",
                        "unreadable": exc.name}, 400)
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
            self._json(self._error(exc), 400)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:
            traceback.print_exc()
            err = self._error(exc)
            if err["error"] == str(exc):
                err["error"] = f"{type(exc).__name__}: {exc}"
            self._json(err, 500)

    def _error(self, exc: BaseException) -> dict:
        out = {"error": _explain(exc)}
        if "torch" not in sys.modules:  # not a GPU error, and importing a broken PyTorch would print its errors again
            return out
        try:
            from .engine import gpu_failure
        except ImportError:
            return out
        kind = gpu_failure(exc)
        if kind:
            out["gpu"] = kind
            if kind == "failed":
                self.app.gpu_failed = True
        return out

    def _host_ok(self) -> bool:
        """When bound to this machine only, answer only requests addressed to it by a local name.

        A web page elsewhere can point its own host name at 127.0.0.1 (DNS rebinding) and would
        otherwise be able to read the project through the visitor's browser.
        """
        if self.server.server_address[0] not in LOCAL_HOSTS:
            return self._token_ok()
        host = (self.headers.get("Host") or "").strip()
        host = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]  # [::1], [::1]:8765, name:8765
        if host in LOCAL_HOSTS:
            return True
        self._json({"error": "unexpected Host header"}, 403)
        return False

    def _key_ok(self, given: str) -> bool:
        """Compared as bytes: compare_digest refuses text that is not ASCII, and a request can carry any."""
        return hmac.compare_digest(given.encode("utf-8", "replace"), self.token.encode("utf-8"))

    def _token_ok(self) -> bool:
        """On a non-local address every request needs the key printed at start: once as ?token= in the
        address (it is then kept as a cookie for this site), or the cookie itself."""
        if not self.token:
            return True
        from http.cookies import CookieError, SimpleCookie
        try:
            jar = SimpleCookie(self.headers.get("Cookie") or "")
        except CookieError:
            jar = SimpleCookie()
        cookie = f"{TOKEN_COOKIE}_{self.server.server_address[1]}"  # per port: two servers on one computer keep their own keys
        given = jar[cookie].value if cookie in jar else ""
        if given and self._key_ok(given):
            return True
        url = urlparse(self.path)
        q = parse_qs(url.query).get("token", [""])[0]
        if self.command == "GET" and q and self._key_ok(q):
            self._send(303, b"", "text/plain", {"Location": url.path or "/",
                                               "Set-Cookie": f"{cookie}={self.token}; Path=/; HttpOnly; SameSite=Strict"})
            return False
        self._send(403, b"This SemiLabel needs the full address it printed when it started (the one with ?token=).",
                   "text/plain; charset=utf-8")
        return False

    def _same_origin(self) -> bool:
        """Refuse cross-site requests: a web page in the same browser must not drive this server."""
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self._json({"error": "cross-origin request refused"}, 403)
            return False
        return True

    def do_GET(self):
        if self._host_ok():
            self._guard(self._get)

    def do_POST(self):
        if self._host_ok() and self._same_origin():
            self._guard(self._post)

    # ---- GET ------------------------------------------------------------------------------
    def _get(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        app, p = self.app, self.app.project
        if url.path in ("/", "/index.html"):
            return self._static("index.html")
        if url.path.startswith("/static/"):
            return self._static(url.path[len("/static/"):])
        if url.path == "/api/project":
            return self._json(app.info())
        if url.path == "/api/about":
            return self._json(app.about())
        if url.path == "/api/image":
            path = p.image_path(q["name"])
            with open_image(path) as im:
                direct = (im.mode in BROWSER_MODES and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
                          and orientation(im) == 1)
            if direct:
                return self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            # TIFF, 16-bit or EXIF-rotated: show exactly the upright 8-bit image the model sees (kept for reuse)
            key = app.image_key(q["name"])
            data = app.shown.get(key)
            if data is None:
                buf = io.BytesIO()
                Image.fromarray(p.load_image(q["name"])).save(buf, format="PNG", compress_level=1)
                data = app.shown[key] = buf.getvalue()
                while len(app.shown) > 8:
                    app.shown.pop(next(iter(app.shown)))
            return self._send(200, data, "image/png")
        if url.path == "/api/thumb":
            return self._send(200, app.thumb(q["name"]), "image/jpeg", {"Cache-Control": "no-cache"})
        if url.path == "/api/ann":
            return self._json(p.load_ann(q["set"], q["name"]))
        if url.path == "/api/gt":
            gt = p.load_gt(q["name"])
            if gt is None:
                return self._json({"classes": []})
            return self._json({"classes": [{"class_id": int(c), "rle": M.rle_encode(gt == c)}
                                           for c in sorted(set(gt.ravel().tolist())) if c != 0]})
        if url.path == "/api/stats":
            return self._json(stats.compute(p, q.get("a"), q.get("b")))
        if url.path == "/api/stats.csv":
            return self._send(200, stats.objects_csv(p).encode("utf-8"), "text/csv",
                              {"Content-Disposition": 'attachment; filename="semilabel_objects.csv"'})
        if url.path == "/api/settings":
            return self._json(app.settings())
        if url.path == "/api/finetune":
            if not app.job:
                return self._json({"state": "unavailable"})
            st = dict(app.job.status)
            if st.get("state") != "running":
                st["memory"] = app.finetune_memory()
            if st.get("gpu") == "failed":
                app.gpu_failed = True
            if st.get("state") == "running":  # computed now, so a stuck run shows how long nothing has moved
                now = time.time()
                st["elapsed"] = now - st["started"]
                st["idle_s"] = now - st.get("moved", st["started"])
            return self._json(st)
        if url.path == "/api/export/guide":
            path = Path(app.guides[q["id"]])
            return self._send(200, path.read_bytes(), "text/markdown; charset=utf-8")
        if url.path == "/api/export/download":
            path = Path(app.exports[q["id"]])
            return self._send(200, path.read_bytes(), "application/zip",
                              {"Content-Disposition": f'attachment; filename="{path.name}"'})
        self._json({"error": "not found"}, 404)

    def _static(self, rel: str) -> None:
        path = (STATIC / rel).resolve()
        if STATIC.resolve() not in path.parents or not path.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "text/javascript"
        self._send(200, path.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))

    # ---- POST -----------------------------------------------------------------------------
    def _post(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        app, p = self.app, self.app.project
        if url.path == "/api/upload":
            return self._json({"name": p.add_image(q["name"], self._body())})
        raw = self._body()
        d = json.loads(raw.decode("utf-8")) if raw else {}
        if url.path == "/api/ann":
            ann = p.save_ann(d["set"], d["name"], d["objects"], bool(d.get("done")), float(d.get("add_time_s", 0.0)))
            return self._json({"ok": True, "time_s": ann["time_s"], "n": len(ann["objects"])})
        if url.path == "/api/time":
            p.add_time(d["set"], d["name"], min(float(d["seconds"]), 3600.0))
            return self._json({"ok": True})
        if url.path == "/api/classes":
            p.set_classes(d["classes"])
            return self._json({"classes": p.classes})
        if url.path == "/api/sets":
            p.add_set(d["name"])
            return self._json({"sets": p.sets})
        if url.path == "/api/remove":  # moves things to <project>/removed/, never deletes
            kind, what = d["kind"], d["name"]
            if kind == "class":
                p.remove_class(int(what))
            elif kind == "set":
                p.remove_set(what)
            elif kind == "image":
                p.remove_image(what)
                app.thumbs = {k: v for k, v in app.thumbs.items() if not k.startswith(f"{what}:")}
            elif kind == "model":
                from .engine import ZERO_SHOT
                if what == ZERO_SHOT:
                    raise ValueError("the stock decoder cannot be removed")
                if app.job and app.job.running() and app.job.status.get("name") == what:
                    raise ValueError("this model is being trained")
                p.remove_model(what)
                if app.engine:
                    with app.engine.lock:
                        app.engine.decoders.pop(what, None)
                if app.model == what:
                    app.model = ZERO_SHOT
            else:
                raise ValueError(f"cannot remove a {kind!r}")
            return self._json(app.info())
        if url.path == "/api/embed":
            eng = app.need_engine()
            t0 = time.perf_counter()
            cached = eng.is_cached(app.image_key(d["name"]))
            with app.gpu_call():
                eng.embed(app.image_key(d["name"]), loader=lambda: p.load_image(d["name"]))
            return self._json({"ok": True, "cached": cached, "ms": round((time.perf_counter() - t0) * 1000, 1)})
        if url.path == "/api/predict":
            eng = app.need_engine()
            t0 = time.perf_counter()
            model = d.get("model") or app.model
            with app.gpu_call():
                res = eng.predict(app.image_key(d["name"]), lambda: p.load_image(d["name"]), d.get("points"),
                                  d.get("box"), d.get("pick"), model, focus=app.focus and bool(d.get("focus", True)))
            return self._json({"rle": M.rle_encode(res["mask"]), "score": res["score"], "scores": res["scores"],
                               "pick": res["pick"], "model": model, "focus": res["focus"],
                               "ms": round((time.perf_counter() - t0) * 1000, 1)})
        if url.path == "/api/model":
            if d["name"] not in app.models():
                raise ValueError(f"unknown model: {d['name']!r}")
            app.model = d["name"]
            meta = app.project.meta
            ckpt = Path(app.want["checkpoint"]).name if app.engine is not None and app.want.get("checkpoint") else None
            by_ckpt = meta.setdefault("model_by_checkpoint", {})
            if meta.get("model") != app.model or (ckpt and by_ckpt.get(ckpt) != app.model):  # remembered across restarts
                meta["model"] = app.model
                if ckpt:  # and for this checkpoint, so switching away and back finds it again
                    by_ckpt[ckpt] = app.model
                app.project._save_meta()
            return self._json({"model": app.model})
        if url.path == "/api/finetune":
            from .finetune import FinetuneConfig, cpu_config, default_objects_per_step
            eng = app.need_engine()
            ops = d.get("objects_per_step") or default_objects_per_step(eng.device)
            cfg = FinetuneConfig(steps=max(20, min(int(d.get("steps", 400)), 5000)), lr=float(d.get("lr", 1e-4)),
                                 objects_per_step=max(1, min(int(ops), 32)))
            if eng.device.type == "cpu":
                cpu_config(cfg)
            app.job.start(d["set"], d["name"], cfg)
            return self._json(app.job.status)
        if url.path == "/api/envcheck":  # "Check again" in AI settings: the GPU only if it is the device chosen
            eng = app.engine
            dev = eng.device.type if eng is not None else app.want.get("device")
            gpu = bool(d["gpu"] if "gpu" in d else dev != "cpu") and not app.gpu_failed and not app.cpu_only
            app.run_check(want_gpu=gpu, checkpoint=app.want.get("checkpoint"))
            return self._json(app.settings())
        if url.path == "/api/settings":
            return self._json(app.apply_settings(bool(d.get("assist", True)), d.get("checkpoint"), d.get("device")))
        if url.path == "/api/finetune/cancel":
            if app.job is not None:  # nothing to cancel when AI assist is off
                app.job.cancel()
            return self._json({"ok": True})
        if url.path == "/api/export":
            opts = dict(d.get("options") or {})
            res = X.export(p, p.check_set(d["set"]), list(d["formats"]), opts)
            res["guide_id"] = f"g{len(app.guides) + 1}"
            app.guides[res["guide_id"]] = res["guide"]
            if res.get("zip"):
                res["download"] = f"x{len(app.exports) + 1}"
                app.exports[res["download"]] = res["zip"]
            return self._json(res)
        self._json({"error": "not found"}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second process bind a port that is already in use, so a
    # forgotten server for another project would quietly keep answering. Ask for the port alone.
    allow_reuse_address = sys.platform != "win32"

    def handle_error(self, request, client_address):
        # a browser closing an idle kept-alive connection is normal, not worth a traceback
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(app: App | None, host: str = "127.0.0.1", port: int = 8765) -> Server:
    """Bind the port. ``app`` may be set later on ``server.RequestHandlerClass.app``."""
    handler = type("BoundHandler", (Handler,), {"app": app})
    return Server((host, port), handler)


def lan_address() -> str | None:
    """This computer's address on its network, for the line printed with --host 0.0.0.0; None if there is none.
    Nothing is sent: a UDP socket is only pointed at a private address to see which interface it would use."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") or ip == "0.0.0.0" else ip
    except OSError:
        return None


def stop(server, app, leave=os._exit, wait_s: float = 5.0) -> None:
    """Ctrl+C. Take no more requests, let a save that is being written finish, then leave at once.

    A click or a fine-tuning step may still be computing in another thread. Ending Python the usual
    way while PyTorch computes there makes the process abort ("terminate called without an active
    exception", seen on the CPU with a large checkpoint), so the process is ended directly instead.
    Nothing is lost by that: every label file is written to a temporary file and swapped in, under
    the project's lock, which is held here."""
    print("\nstopped", flush=True)
    try:
        server.server_close()
        if getattr(app, "job", None) is not None:
            app.job.cancel()
        lock = getattr(getattr(app, "project", None), "lock", None)
        if lock is not None:
            lock.acquire(timeout=wait_s)  # kept until the process ends: no save starts after this
    except (KeyboardInterrupt, Exception):  # noqa: BLE001  (a second Ctrl+C, or a fault while stopping: leave anyway)
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    leave(0)


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):  # output sent to a file on a legacy code page: no error on a dash or an arrow
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="SemiLabel annotation server")
    ap.add_argument("project", nargs="?", help="project folder (created if missing); put images in <project>/images or drop them in the UI")
    ap.add_argument("--check", action="store_true", help="check this computer (Python, PyTorch, SAM 2, checkpoints, GPU) and exit")
    ap.add_argument("--checkpoint", default=None, help="SAM 2 checkpoint (.pt); default: $SAM2_CHECKPOINT or ./weights/sam2*.pt")
    ap.add_argument("--config", default=None, help="SAM 2 config name; guessed from the checkpoint file name")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda when available)")
    ap.add_argument("--no-assist", action="store_true", help="manual tools only, do not load SAM 2")
    ap.add_argument("--gpu-trial", action="store_true",
                    help="run the GPU trial again (it runs by itself the first time SAM 2 is to use a GPU here)")
    focus = ap.add_mutually_exclusive_group()
    focus.add_argument("--no-focus", action="store_true",
                       help="skip the zoomed-in second pass on small objects (faster on slow hardware, coarser edges)")
    focus.add_argument("--focus", action="store_true",
                       help="keep the zoomed-in second pass on a CPU too (off there by default: it costs seconds per click)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args(argv)
    if ":" in a.host:
        ap.error("--host takes an IPv4 address or a host name; IPv6 addresses are not supported")
    if a.check:
        sys.exit(envcheck.main_check(a.project, gpu_trial=a.gpu_trial, device=a.device))
    if not a.project:
        ap.error("the project folder is required (or --check to test this computer)")

    try:
        project = Project(a.project)
    except ValueError as exc:  # project.json and its backup both unreadable
        sys.exit(str(exc))
    for msg in project.problems:
        print("warning:", msg)
    try:  # take the port first: no point loading SAM 2 if another server already has it
        server = make_server(None, a.host, a.port)
    except OSError as exc:
        sys.exit(f"cannot listen on {a.host}:{a.port} ({exc.strerror or exc}). Another SemiLabel may be running: "
                 f"stop it, or start this one with --port {a.port + 1}")
    app = App(project)
    app.cpu_only = a.device == "cpu"
    app.config = a.config
    app.focus_cli = True if a.focus else False if a.no_focus else None
    saved = project.meta.get("ai") or {}  # what the AI settings dialog chose last time
    if a.no_assist:
        app.ai_state, app.assist_error = "off", "started with --no-assist"
    elif not saved.get("assist", True):
        app.ai_state, app.assist_error = "off", "AI assist is switched off (AI settings)"
    else:
        explicit = a.checkpoint or os.environ.get("SAM2_CHECKPOINT")
        for label, value in (("--checkpoint", a.checkpoint), ("SAM2_CHECKPOINT", os.environ.get("SAM2_CHECKPOINT"))):
            if value and not Path(value).is_file():  # a path the user typed: stop rather than run without it
                sys.exit(f"error: {label} points to {value}, which is not a file")
            if value:
                break
        want_dev = a.device or saved.get("device")
        failed = None if (a.gpu_trial or a.device or want_dev == "cpu") else gputrial.still_failed()
        if failed:  # the GPU trial found this GPU unsafe: leave it closed, not even the short test
            want_dev, app.trial = "cpu", failed
            print(f"note: the GPU trial of {failed.get('when', '?')} chose the CPU ({failed['reason']}); the GPU is "
                  "not opened. After a driver update, start once with --gpu-trial.", flush=True)
        from .checkpoints import list_checkpoints as _found  # no PyTorch here: the check comes first
        planned = explicit or next((c for c in _found(None) if Path(c).name == saved.get("checkpoint")), None)
        print("checking this computer (PyTorch, SAM 2" + (", GPU" if want_dev != "cpu" else "") + ") ...", flush=True)
        checked_gpu = want_dev != "cpu"  # what the check below assumed; a GPU trial may still choose the CPU
        rep = app.run_check(want_gpu=checked_gpu, checkpoint=planned)
        print("\n".join(envcheck.report_lines(rep, fixes=True)), flush=True)
        app.gpu_info()  # after the check (a broken PyTorch is not imported here) and before any model is built
        ckpt = None
        if not rep["ai"]:
            app.ai_state, app.assist_error = "off", rep["ai_reason"]
        else:
            usable = {Path(c).name: c for c in envcheck.usable_checkpoints(explicit)}
            if want_dev != "cpu":  # the GPU may be used: tried once per computer the way labelling uses it
                trial = gputrial.obtain(rep, list(usable.values()), force=a.gpu_trial)
                if trial and not trial.get("device"):
                    print(f"note: {trial['reason']}", flush=True)
                    trial = None
                if trial:
                    app.trial = trial
                    if trial["device"] == "cuda" and trial.get("steps") is not None:
                        # the suggestion and the memory lines for the largest size that passed (files only, no new probe)
                        rep = app.run_check(want_gpu=True, checkpoint=planned, refresh=True)
                    gputrial.add_item(app.env, trial)
                    mark = {"fail": "FAIL", "warn": "warn"}.get(gputrial.item(trial)["status"], "ok  ")
                    print(f"  {mark}  GPU trial: {gputrial.summary(trial)}", flush=True)
                    forced, note = gputrial.start_device(a.device, saved.get("device"), trial)
                    if note:
                        print(f"note: {note}", flush=True)
                    if forced == "cpu":
                        want_dev = "cpu"
                        if not explicit and saved.get("checkpoint") not in usable:  # nothing chosen: the CPU's pick
                            have = envcheck.memory_have_gb()
                            rep = dict(rep, recommended=Path(envcheck.recommend(list(usable.values()), None, have) or "").name or None)
            if explicit:
                ckpt = explicit
                if envcheck.check_checkpoint(explicit)[0] == "fail":
                    sys.exit(f"error: {envcheck.check_checkpoint(explicit)[1]}")
            elif saved.get("checkpoint") in usable:  # chosen in AI settings last time
                ckpt = usable[saved["checkpoint"]]
            else:  # nothing chosen yet: the largest that fits this GPU (the smallest on the CPU)
                ckpt = usable.get(rep["recommended"]) or next(iter(usable.values()), None)
                if saved.get("checkpoint") and ckpt:
                    print(f"note: {saved['checkpoint']} (chosen last time) is missing or damaged; using {Path(ckpt).name}", flush=True)
        if ckpt:
            device = want_dev
            if device == "cuda" and not a.device and not app.gpu_info()["available"]:
                device = None  # remembered GPU, but none here now
            gpu = rep["gpu"]
            if device != "cpu" and gpu is not None and not gpu.get("ok"):
                if device == "cuda" or "failed" in (gpu.get("reason") or "") or "did not finish" in (gpu.get("reason") or "") \
                        or "does not support" in (gpu.get("reason") or ""):
                    print(f"note: the GPU is not used: {gpu.get('reason')}. SAM 2 runs on the CPU.", flush=True)
                device = "cpu"
            try:
                app.load_ai(ckpt, device)
                if checked_gpu and app.engine.device.type == "cpu":  # the memory line for what now runs (CPU, ckpt)
                    app.run_check(want_gpu=False, checkpoint=ckpt, refresh=True)
            except Exception as exc:  # noqa: BLE001  e.g. a CUDA error: keep serving, the page offers the CPU
                traceback.print_exc()
                app.ai_state, app.assist_error = "error", _explain(exc)
                app.want.update(assist=True, checkpoint=ckpt, device=device or "cuda")
    engine = app.engine
    if engine is not None and engine.device.type == "cpu":
        print("note: SAM 2 runs on the CPU: each new image takes seconds to read, the hover preview is off\n"
              "      and so is the zoomed-in pass on small objects (--focus turns it on, at seconds per click).", flush=True)
        import torch
        gpu = app.gpu_check
        if torch.version.cuda is None and envcheck.has_nvidia_driver():
            print(f"      This PyTorch ({torch.__version__}) is the CPU-only build. Nothing to do if the CPU is what you want.\n"
                  "      To use this computer's NVIDIA GPU, install the CUDA build of torch and torchvision from\n"
                  "      https://pytorch.org (README, Manual install step 1; or run install.py without --cpu).", flush=True)
        elif app.trial and app.trial.get("device") == "cpu":
            print(f"      The GPU trial chose the CPU ({app.trial['reason']}).", flush=True)
        elif gpu is None:  # the GPU was not tested: the CPU was asked for
            print(f"      The CPU was chosen (--device cpu). {CPU_ONLY_HINT}" if app.cpu_only else
                  "      The CPU was chosen in AI settings last time. To use the GPU, choose it in AI settings.", flush=True)
        elif gpu.get("ok"):
            print(f"      The GPU ({gpu.get('name', 'GPU')}) passed the check; choose it in AI settings to use it.", flush=True)
        elif "no NVIDIA GPU" in (gpu.get("reason") or ""):
            print("      No NVIDIA GPU or driver was found.", flush=True)
    elif engine is None:
        print(f"SAM 2 not loaded, manual tools only: {app.assist_error}", flush=True)
    if engine is not None or not any(i["status"] == "fail" and i["key"] in envcheck.BLOCKING for i in (app.env or {}).get("items", [])):
        dl = (app.settings().get("download") or {}).get(engine.device.type if engine is not None else "cpu")
        if dl:
            print("note: " + envcheck.download_line(dl).replace("\n        ", "\n      "), flush=True)
    del engine  # the App owns it: a reference here would keep a replaced model in memory
    server.RequestHandlerClass.app = app
    shown = a.host
    if a.host in ("0.0.0.0", ""):  # every address of this computer: show one that another computer can open
        shown = lan_address() or "THIS-COMPUTERS-ADDRESS"
    url = f"http://{shown}:{a.port}/"
    if a.host not in LOCAL_HOSTS:  # reachable from other computers: only with the key in this address
        server.RequestHandlerClass.token = secrets.token_urlsafe(18)
        url += f"?token={server.RequestHandlerClass.token}"
    print(f"SemiLabel {__version__}, project {project.root}\nopen {url}   (Ctrl+C to stop)", flush=True)
    if a.host not in LOCAL_HOSTS:
        print("warning: listening on a non-local address. Anyone with the address above (it holds the key) can open\n"
              "         and change this project; share it only with people you trust, on a network you trust (no HTTPS).",
              flush=True)
    if shown != a.host:
        print(f"note: listening on every address of this computer ({a.host}); the address above is the one found for\n"
              "      the network. On this computer itself, use 127.0.0.1 in its place.", flush=True)
    if a.open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop(server, app)


if __name__ == "__main__":
    main()

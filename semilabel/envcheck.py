"""System check: what this computer can run, tested before SemiLabel turns a feature on.

PyTorch, the SAM 2 package and the GPU are tried in a separate Python process with a time limit, so a
broken install, a PyTorch build that does not support the GPU, or a driver that hangs costs a message
instead of a crashed or frozen server. Standard library only here; torch is imported only in that process.

    semilabel --check            the full report, exit code 0 when nothing failed
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PROBE_TIMEOUT = 120  # seconds: a first import of torch from a slow disk can take half a minute

# Official SAM 2.1 downloads, in bytes: a different size usually means an interrupted download.
OFFICIAL_BYTES = {"sam2.1_hiera_tiny.pt": 156008466, "sam2.1_hiera_small.pt": 184416285,
                  "sam2.1_hiera_base_plus.pt": 323606802, "sam2.1_hiera_large.pt": 898083611}
# GPU memory of the whole process (CUDA included), GB, measured on an RTX 4090 with 64 images cached:
# labelling, and the peak while fine-tuning with 8 objects per step (README, "All four sizes").
NEED_GB = {"tiny": (2.2, 3.0), "small": (2.2, 3.0), "base_plus": (2.4, 3.3), "large": (3.1, 4.0)}
from .checkpoints import SIZES, download_command, paste_note  # noqa: E402  tiny first; no PyTorch needed
NUMPY_FIX = ("This PyTorch does not work with the installed NumPy. On a Jetson, pip install \"numpy<2\"; "
             "elsewhere reinstall torch so that both come from the same release.")
SMALL_GPU_GB = 6  # below this, fine-tuning uses 2 objects per step (finetune.default_objects_per_step)
# Peak memory of the SemiLabel process while fine-tuning, GB (working set), measured with the Carinthia-S demo:
# on the CPU tiny 4.0 and base_plus 4.4 (4-core laptop), small 2.9 (desktop), large estimated from those; with a
# GPU of its own the model stays there and the process peaked at 2.5 GB (RTX 4090, large); on a GPU that shares
# its memory with the CPU (Jetson) the GPU needs above count, large measured at 6.3 GB.
RAM_NEED_GB = {"cpu": {"tiny": 4.0, "small": 4.1, "base_plus": 4.4, "large": 5.2},
               "gpu": {"tiny": 2.5, "small": 2.5, "base_plus": 2.5, "large": 2.5},
               "shared": {"tiny": 3.0, "small": 3.0, "base_plus": 3.3, "large": 6.3}}
RAM_MARGIN_GB = 0.5  # room for the browser and what else grows meanwhile
MIN_RAM_GB = 4       # below this, any checkpoint is tight

_PROBE = r'''
import json, sys, time
want_gpu = sys.argv[1] == "1"
r = {"steps": {}}
def step(name, fn):
    print("SEMILABEL_STEP " + name, flush=True)
    t = time.time()
    try:
        v = fn()
    except BaseException as e:  # noqa: BLE001
        r["steps"][name] = {"ok": False, "error": (type(e).__name__ + ": " + str(e)).strip()[:600]}
        print("SEMILABEL_PART " + json.dumps(r), flush=True)
        return None
    r["steps"][name] = {"ok": True, "s": round(time.time() - t, 2)}
    print("SEMILABEL_PART " + json.dumps(r), flush=True)  # kept if a later test hangs
    return v if v is not None else True
torch = step("torch", lambda: __import__("torch"))
if torch:
    r["torch"], r["cuda_build"] = torch.__version__, torch.version.cuda
    def interop():
        import numpy as np
        r["numpy"] = np.__version__
        a = torch.from_numpy(np.arange(6, dtype=np.float32))
        assert float((a * 2).numpy().sum()) == 30.0
    step("numpy", interop)
    def cpu():
        x, w = torch.randn(1, 3, 64, 64), torch.randn(8, 3, 3, 3)
        assert bool(torch.isfinite(torch.nn.functional.conv2d(x, w, padding=1)).all())
    step("cpu", cpu)
    def sam2_ok():
        __import__("sam2.build_sam")
        from sam2.utils.transforms import SAM2Transforms
        SAM2Transforms(resolution=64, mask_threshold=0.0)  # as building the predictor does: torch.jit.script inside
    step("sam2", sam2_ok)
    if want_gpu:
        import os
        r["cuda_visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        r["cuda_available"] = bool(torch.cuda.is_available())
        # a GPU hidden with CUDA_VISIBLE_DEVICES can still count as "available" (Windows): no device, nothing to test
        r["gpu_present"] = r["cuda_available"] and torch.cuda.device_count() > 0
        if r["gpu_present"]:
            def gpu():
                p = torch.cuda.get_device_properties(0)
                g = r["gpu"] = {"name": p.name, "total_mb": p.total_memory // 2**20, "cc": "%d.%d" % (p.major, p.minor),
                                "integrated": bool(getattr(p, "is_integrated", False))}
                free, _ = torch.cuda.mem_get_info()
                g["free_mb"] = free // 2**20
                d = torch.device("cuda")
                a = torch.randn(1024, 1024, device=d)
                b = a @ a                                                     # cuBLAS
                y = torch.nn.functional.conv2d(torch.randn(1, 3, 256, 256, device=d),
                                               torch.randn(16, 3, 3, 3, device=d), padding=1)  # cuDNN
                mb = max(64, min(512, g["free_mb"] // 4))                     # memory that is really there
                big = torch.empty(mb * 2**18, device=d)
                big.fill_(1.0)
                s = float(big[:1000].sum())
                torch.cuda.synchronize()
                assert bool(torch.isfinite(b).all()) and bool(torch.isfinite(y).all()) and s == 1000.0
            step("gpu", gpu)
print("SEMILABEL_PROBE " + json.dumps(r), flush=True)
'''


def probe(want_gpu: bool, timeout: float | None = None) -> dict:
    """Run the tests in a child Python. Returns the child's report, plus "error" when it did not finish."""
    t0 = time.time()
    timeout = timeout or PROBE_TIMEOUT
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if not want_gpu:  # nothing in the child may open the GPU, not even by importing SAM 2 (a weak or faulty GPU)
        env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE, "1" if want_gpu else "0"], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
        out, err, hung = done.stdout, done.stderr, False
    except subprocess.TimeoutExpired as exc:
        dec = lambda b: b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")  # noqa: E731
        out, err, hung = dec(exc.stdout), dec(exc.stderr), True
    except OSError as exc:
        return {"steps": {}, "error": f"could not start Python ({exc})", "seconds": 0.0}
    lines = out.splitlines()
    rep = next((json.loads(line[len("SEMILABEL_PROBE "):]) for line in lines if line.startswith("SEMILABEL_PROBE ")), None)
    if rep is None:
        started = [line[len("SEMILABEL_STEP "):] for line in lines if line.startswith("SEMILABEL_STEP ")]
        last = started[-1] if started else "start"
        parts = [line[len("SEMILABEL_PART "):] for line in lines if line.startswith("SEMILABEL_PART ")]
        rep = dict(json.loads(parts[-1]) if parts else {"steps": {}}, stuck_at=last)  # what passed before it stopped
        tail = " ".join(err.strip().splitlines()[-2:])[:400]
        rep["error"] = (f"the {last} test did not finish within {timeout:.0f} s" if hung
                        else f"the test process stopped during the {last} test" + (f": {tail}" if tail else ""))
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def _size(checkpoint: str) -> str | None:
    stem = Path(checkpoint).stem
    return next((s for s in reversed(SIZES) if stem.endswith("_" + s)), None)


def memory_gb() -> tuple[float | None, float | None]:
    """Total and available RAM in GB, or None where the system does not say."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                            ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ve", ctypes.c_ulonglong)]
            m = MS()
            m.len = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.total / 2**30, m.avail / 2**30
        elif Path("/proc/meminfo").is_file():
            kv = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines() if ln.split()[1:]}
            return kv["MemTotal"] / 2**20, kv.get("MemAvailable", kv.get("MemFree", 0)) / 2**20
    except Exception:  # noqa: BLE001 - informational only
        pass
    return None, None


def process_memory_gb() -> float:
    """Memory this process holds now (working set / resident), GB; 0 where the system does not say."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t),
                            ("ws", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                            ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
            m = PMC(); m.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            gpmi = ctypes.windll.psapi.GetProcessMemoryInfo  # argtypes: the handle (-1) does not fit a C int
            gpmi.argtypes, gpmi.restype = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD], wintypes.BOOL
            if gpmi(k32.GetCurrentProcess(), ctypes.byref(m), m.cb):
                return m.ws / 2**30
        elif Path("/proc/self/status").is_file():
            for ln in Path("/proc/self/status").read_text().splitlines():
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 2**20
    except Exception:  # noqa: BLE001 - informational
        pass
    return 0.0


def ram_need_gb(checkpoint: str | None, kind: str) -> float | None:
    """Peak memory of SemiLabel while fine-tuning ``checkpoint``; kind: cpu, gpu (its own memory) or shared."""
    size = _size(checkpoint) if checkpoint else None
    return RAM_NEED_GB.get(kind, {}).get(size) if size else None


def memory_kind(gpu: dict | None) -> str:
    """Which RAM_NEED_GB row applies: the CPU, a GPU of its own, or a GPU sharing the CPU's memory."""
    return ("shared" if gpu.get("integrated") else "gpu") if gpu and gpu.get("ok") else "cpu"


def _rank(checkpoint: str) -> int:
    s = _size(checkpoint)
    return SIZES.index(s) if s in SIZES else -1


def memory_advice(checkpoint: str | None, checkpoints: list[str], kind: str, have_gb: float | None) -> dict | None:
    """None when fine-tuning ``checkpoint`` fits in ``have_gb`` (free memory plus what SemiLabel holds);
    else what it needs and the largest smaller checkpoint among ``checkpoints`` that fits (None if none)."""
    need = ram_need_gb(checkpoint, kind)
    if not need or have_gb is None or have_gb >= need + RAM_MARGIN_GB:
        return None
    smaller = sorted((c for c in checkpoints if _rank(c) < _rank(checkpoint) and ram_need_gb(c, kind)
                      and (kind != "shared" or _size(c) in ("tiny", "small"))), key=_rank)  # as the GPU memory check says
    fit = [c for c in smaller if have_gb >= ram_need_gb(c, kind) + RAM_MARGIN_GB]
    best = fit[-1] if fit else None
    return {"size": _size(checkpoint), "need": need, "have": round(have_gb, 1), "margin": RAM_MARGIN_GB,
            "smallest": _rank(checkpoint) == 0,
            "suggest": Path(best).name if best else None, "suggest_size": _size(best) if best else None,
            "suggest_need": ram_need_gb(best, kind) if best else None}


CHECKPOINT_MB = {"tiny": 149, "small": 176, "base_plus": 309, "large": 856}  # download sizes in MiB, as listed elsewhere
BLOCKING = ("python", "torch", "numpy", "cpu", "sam2")  # items without which SAM 2 cannot run at all


def better_download(have: list[str], gpu: dict | None, have_gb: float | None, trial: dict | None = None) -> dict | None:
    """A checkpoint that is not downloaded but would suit this computer clearly better than those that are,
    with its link; None when what is there is good enough. On the CPU (``gpu`` None or not passed): tiny,
    when neither tiny nor small is there (base_plus and large read an image 2-5 times slower). On a GPU: the
    largest that fine-tunes on it (smaller than any size that failed the GPU trial, ``trial``) when it is not
    there: the ones there are smaller (better masks) or too large. With none downloaded: the one for this device."""
    from .checkpoints import CHECKPOINTS, CHECKPOINT_URL
    names = {Path(c).name for c in have}
    best = recommend(list(CHECKPOINTS), gpu, have_gb, trial)
    if not best or best in names:
        return None
    on_gpu = bool(gpu and gpu.get("ok"))
    ranks = [_rank(n) for n in names if _rank(n) >= 0]
    if ranks and not on_gpu and min(ranks) <= 1:
        return None
    why = ("no checkpoint is downloaded yet" if not ranks else
           "it reads an image several times faster on the CPU" if not on_gpu else
           "the ones downloaded are too large for this GPU" if min(ranks) > _rank(best) else
           "better masks, and it fine-tunes on this GPU")
    return {"name": best, "size": _size(best), "mb": CHECKPOINT_MB.get(_size(best) or ""), "why": why,
            "url": CHECKPOINT_URL.format(name=best), "device": "GPU" if on_gpu else "CPU"}


def download_line(d: dict) -> str:
    """One line for the terminal about a better_download result."""
    if d["why"] == "no checkpoint is downloaded yet":
        return (f"To use SAM 2 on this computer's {d['device']}, download {d['name']} ({d['mb']} MB): no checkpoint "
                f"is downloaded yet.\n        -> Run: {download_command(d['size'])}{paste_note(download_command(d['size']))}\n"
                f"           (or download {d['url']}\n"
                "           and put it in the weights folder; README, Manual install step 3).")
    return (f"Better for this computer's {d['device']}: {d['name']} ({d['mb']} MB; {d['why']}), not downloaded.\n"
            f"        -> Run: {download_command(d['size'])}{paste_note(download_command(d['size']))}\n"
            f"           (or download {d['url']}\n"
            "           and put it in the weights folder; README, Manual install step 3).")


def memory_fix(adv: dict) -> str:
    """What to do, in one sentence, for a memory_advice result."""
    if adv["suggest"]:
        return (f"Choose {adv['suggest_size']} in AI settings (about {adv['suggest_need']:.1f} GB while fine-tuning), "
                "or close other programs.")
    if adv["smallest"]:
        return f"Close other programs: {adv['size']} is the smallest checkpoint. Labelling needs less than fine-tuning."
    smaller = [s for s in SIZES[:SIZES.index(adv["size"])] if s in ("tiny", "small")] if adv["size"] in SIZES else []
    return ("Close other programs, or use a smaller checkpoint (README, Install: download "
            + (" or ".join(smaller) or "tiny") + ").")


def _is_oom(err: str) -> bool:
    from .gputrial import is_oom
    return is_oom(err)


def usable_checkpoints(extra: str | None = None) -> list[str]:
    """The checkpoint files that can be loaded (no PyTorch needed), smallest first: the weights folder and ``extra``."""
    try:
        from .checkpoints import list_checkpoints
    except ImportError:
        return []
    return [c for c in list_checkpoints(extra) if check_checkpoint(c)[0] != "fail"]


def memory_have_gb() -> float | None:
    """Memory SemiLabel can use now, GB: what is free plus what it already holds; None where the system does not say."""
    free = memory_gb()[1]
    return None if free is None else free + process_memory_gb()


def check_checkpoint(path: str) -> tuple[str, str]:
    """("ok" | "warn" | "fail", detail) for one checkpoint file."""
    p = Path(path)
    if not p.is_file():
        return "fail", f"{p.name}: not found"
    size = p.stat().st_size
    if not zipfile.is_zipfile(p):
        return "fail", (f"{p.name} ({size / 2**20:.0f} MB) is damaged or incomplete; download it again")
    want = OFFICIAL_BYTES.get(p.name)
    if want and size != want:
        return "warn", (f"{p.name} is {size / 2**20:.0f} MB, the official file {want / 2**20:.0f} MB; "
                        "if it was downloaded, the download may have been cut short")
    return "ok", f"{p.name} ({size / 2**20:.0f} MB)"


def objects_per_step(total_mb: float, integrated: bool) -> int:
    """Objects per fine-tuning step: 2 on a GPU that shares its memory with the CPU or has under 6 GB, else 8.
    One rule for the system check and for fine-tuning (finetune.default_objects_per_step)."""
    return 2 if integrated or 0 < total_mb < SMALL_GPU_GB * 1024 else 8


def fits(checkpoint: str, gpu: dict) -> tuple[bool, bool]:
    """(labelling fits, fine-tuning with 8 objects per step fits) on this GPU, from the needs measured on an
    RTX 4090. The second is only used to pick a checkpoint, on the safe side: a GPU under 6 GB trains
    2 objects per step and needs less (base_plus peaked at 2.4 GB on a 4 GB GTX 1050 Ti)."""
    need = NEED_GB.get(_size(checkpoint) or "", (0.0, 0.0))
    total = gpu.get("total_mb", 0) / 1024
    return total >= need[0], total >= need[1] + 0.5


def recommend(checkpoints: list[str], gpu: dict | None, have_gb: float | None = None,
              trial: dict | None = None) -> str | None:
    """The largest checkpoint whose fine-tuning fits this GPU, else the largest that fits for labelling
    (tiny or small on a GPU that shares its memory with the CPU, the smallest on the CPU). With ``have_gb``
    (free memory plus what SemiLabel holds), no larger than what fine-tunes in that memory."""
    if not checkpoints:
        return None
    ranked = sorted(checkpoints, key=_rank)
    if gpu and gpu.get("ok") and trial:  # on the GPU no size larger than one that did not pass the trial
        from .gputrial import cap_rank
        cap = cap_rank(trial)
        if cap is not None:
            ranked = [c for c in ranked if _rank(c) < cap] or ranked[:1]
    if not gpu or not gpu.get("ok"):
        pick = ranked[0]  # the CPU: the smallest reads fastest
    elif gpu.get("integrated"):
        pick = ([c for c in ranked if _size(c) in ("tiny", "small")] or ranked[:1])[-1]
    else:
        train = [c for c in ranked if fits(c, gpu)[1]]
        label = [c for c in ranked if fits(c, gpu)[0]]
        pick = (train or label or ranked[:1])[-1]
    adv = memory_advice(pick, ranked, memory_kind(gpu), have_gb)
    return next((c for c in ranked if Path(c).name == adv["suggest"]), pick) if adv and adv["suggest"] else pick


def has_nvidia_driver() -> bool:
    return bool(shutil.which("nvidia-smi")) or Path("/etc/nv_tegra_release").exists()


def cpu_build_reason() -> str:
    """Why the GPU line is off when PyTorch is the CPU-only build: on a computer without an NVIDIA GPU that
    build is the right one, and the line must not read as something to repair."""
    return ("this PyTorch is the CPU-only build" if has_nvidia_driver()
            else "no NVIDIA GPU found; this PyTorch is the CPU build, which is the right one here")


def cpu_build_hint() -> str:
    return ("Nothing to do if the CPU is what you want. To use the NVIDIA GPU, install the CUDA build of torch and "
            "torchvision from https://pytorch.org (README, Manual install step 1; or run install.py without --cpu)."
            if has_nvidia_driver() else "")


def run_check(project_root: str | Path | None = None, want_gpu: bool = True, checkpoint: str | None = None,
              checkpoints: list[str] | None = None, timeout: float | None = None,
              gpu_known: dict | None = None, own_gb: float = 0.0, previous: dict | None = None,
              reuse_probe: bool = False, gpu_off_hint: str | None = None, trial: dict | None = None) -> dict:
    """The whole check. ``ai`` says whether SAM 2 can be used at all, ``gpu`` whether the GPU passed
    (None: not tested), ``items`` what to show. ``checkpoint`` is the one about to be used, if known.
    ``gpu_known``: the GPU's last result, while SAM 2 runs on it. It is not tested again then: a second
    process opening the GPU next to a model in use broke the driver on a laptop (GTX 1050 Ti, Optimus).
    ``own_gb``: memory the calling SemiLabel already holds, which counts as available to it.
    ``previous``: the last check. With ``gpu_known`` its PyTorch and SAM 2 results are reused and no child process
    starts at all: on that laptop even a child that only imported the CUDA build of PyTorch broke the driver.
    ``reuse_probe``: reuse them anyway (a refresh after switching checkpoint or device: memory and files only).
    ``gpu_off_hint``: what to do to test a GPU that was left closed (the page's AI settings by default)."""
    items: list[dict] = []

    def add(key, label, status, detail, fix=""):
        items.append({"key": key, "label": label, "status": status, "detail": detail, "fix": fix})

    t0 = time.time()
    py = sys.version_info
    add("python", "Python", "ok" if py >= (3, 10) else "fail", platform.python_version(),
        "" if py >= (3, 10) else "SemiLabel needs Python 3.10 or newer")
    reuse = bool(previous and previous.get("probe") and not previous["probe"].get("error")
                 and (gpu_known is not None or reuse_probe)
                 # a GPU check cannot reuse a probe that did not test the GPU
                 and (gpu_known is not None or not want_gpu or "steps" in previous["probe"]
                      and "gpu" in previous["probe"]["steps"]))
    rep = dict(previous["probe"]) if reuse else probe(want_gpu and gpu_known is None, timeout)
    steps = rep.get("steps", {})

    def failed(name):
        s = steps.get(name)
        return None if s is None else (None if s["ok"] else s["error"])

    torch_ok = bool(steps.get("torch", {}).get("ok"))
    if rep.get("error") and not torch_ok:
        add("torch", "PyTorch", "fail", rep["error"], "Run semilabel --check in a terminal to see the full message.")
    elif not torch_ok:
        why = failed("torch") or "not tested"
        add("torch", "PyTorch", "fail", why, NUMPY_FIX if "numpy" in why.lower() else
            "Install torch and torchvision together from https://pytorch.org (README, Manual install step 1).")
    else:
        kind = f"CUDA {rep['cuda_build']}" if rep.get("cuda_build") else "CPU-only build"
        add("torch", "PyTorch", "ok", f"{rep['torch']} ({kind})")
        if failed("numpy"):
            add("numpy", "NumPy", "fail", failed("numpy"), NUMPY_FIX)
        if failed("cpu"):
            add("cpu", "PyTorch on the CPU", "fail", failed("cpu"), "Reinstall PyTorch (README, Manual install step 1).")
        if failed("sam2") and "jit" in failed("sam2"):  # PyTorch 2.16 dropped torch.jit.script, which SAM 2 uses
            add("sam2", "SAM 2 package", "fail", f"SAM 2 does not work with PyTorch {rep.get('torch')}: {failed('sam2')}",
                "Install PyTorch 2.11 or older, with torchvision, as README, Manual install step 1 says.")
        elif failed("sam2"):
            add("sam2", "SAM 2 package", "fail", failed("sam2"),
                "pip install --no-build-isolation \"git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4\" (README, Manual install step 2).")
        elif "sam2" in steps:
            add("sam2", "SAM 2 package", "ok", "installed" + (" (result of the last check)" if reuse else ""))

    # checkpoints
    if checkpoints is None:
        try:
            from .checkpoints import list_checkpoints
            checkpoints = list_checkpoints(checkpoint)
        except Exception:  # noqa: BLE001 - informational: list what was given
            checkpoints = [checkpoint] if checkpoint else []
    usable = []
    for c in checkpoints:
        st, detail = check_checkpoint(c)
        if st != "fail":
            usable.append(c)
        add("checkpoint", "Checkpoint", st, detail, "" if st == "ok" else
            "Download it again from the link in the README (Manual install step 3).")
    if not checkpoints:
        add("checkpoint", "Checkpoint", "fail", "no SAM 2 checkpoint found in the weights folder",
            f"Run `{download_command('tiny')}` (or small, base_plus, large), or download one into a folder named weights "
            f"(README, Manual install step 3).{paste_note(download_command('tiny'), own_line=False)}")

    # GPU
    gpu: dict | None = None
    if want_gpu and torch_ok and gpu_known is not None:
        gpu = dict(gpu_known, in_use=True)
        shared = " shared with the CPU" if gpu.get("integrated") else ""
        add("gpu", "GPU", "ok", f"{gpu.get('name', 'GPU')}, {gpu.get('total_mb', 0) / 1024:.1f} GB{shared}: SAM 2 runs on it, "
            f"so it is not tested again (passed at {gpu.get('tested_at', 'start')})")
    elif want_gpu and torch_ok:
        g = rep.get("gpu") or {}
        if not rep.get("cuda_build"):
            gpu = {"ok": False, "reason": cpu_build_reason()}
            add("gpu", "GPU", "off", gpu["reason"], cpu_build_hint())
        elif not rep.get("gpu_present") and not rep.get("error"):
            hidden = rep.get("cuda_visible")
            # a driver, but the GPU is hidden from this program (on Linux torch then reports no CUDA at all)
            if hidden is not None and (rep.get("cuda_available") or hidden.strip() in ("", "-1")):
                gpu = {"ok": False, "reason": f"no GPU visible: CUDA_VISIBLE_DEVICES is set to {hidden!r}"}
                add("gpu", "GPU", "off", gpu["reason"],
                    "Labelling runs on the CPU; to use the GPU, start SemiLabel without CUDA_VISIBLE_DEVICES.")
            else:
                gpu = {"ok": False, "reason": "no NVIDIA GPU or driver found"}
                add("gpu", "GPU", "off", gpu["reason"], "Labelling runs on the CPU; update the NVIDIA driver if there is a GPU.")
        else:
            err = failed("gpu") or (rep.get("error") if rep.get("stuck_at") == "gpu" else None)
            gpu = dict(g, ok=err is None and bool(steps.get("gpu", {}).get("ok")), tested_at=time.strftime("%H:%M:%S"))
            name = g.get("name", "GPU")
            on = f" on {g['name']}" if g.get("name") else ""
            if gpu["ok"]:
                total = g["total_mb"] / 1024
                shared = " shared with the CPU" if g.get("integrated") else ""
                add("gpu", "GPU", "ok", f"{name}, {total:.1f} GB{shared}, compute capability {g['cc']}; "
                    f"test passed in {steps['gpu']['s']:.1f} s")
            else:
                why = err or rep.get("error") or "the GPU test failed"
                if "no kernel image" in why or "not compatible" in why or "sm_" in why:
                    gpu["reason"] = (f"this PyTorch {rep.get('torch')} does not support {name} "
                                     f"(compute capability {g.get('cc', '?')})")
                    fix = "Install a PyTorch build that lists this GPU (pytorch.org, an older CUDA version), or use the CPU."
                elif "did not finish" in why:
                    gpu["reason"] = f"the GPU test{on} did not finish: the driver may be hung"
                    fix = "Restart the computer or update the NVIDIA driver; until then SemiLabel uses the CPU."
                elif _is_oom(why):  # a Jetson says so with an internal NVML check, not with "out of memory"
                    gpu["reason"] = f"the GPU test{on} ran out of memory: other programs hold most of the GPU's memory"
                    fix = "Close other programs that use memory, then check again; until then SemiLabel uses the CPU."
                else:
                    gpu["reason"] = f"the GPU test{on} failed: {why.splitlines()[0][:200]}"
                    fix = "Update the NVIDIA driver; until then SemiLabel uses the CPU."
                add("gpu", "GPU", "fail", gpu["reason"], fix)
    elif not want_gpu and previous and any(i["key"] == "gpu" for i in previous["items"]):  # what the GPU did last time
        gpu = {k: v for k, v in (previous.get("gpu") or {}).items() if k != "in_use"} or None
        for i in previous["items"]:
            if i["key"] != "gpu":
                continue
            i = dict(i)
            if i["status"] == "ok" and gpu and gpu.get("ok"):  # not "SAM 2 runs on it": SAM 2 now runs on the CPU
                shared = " shared with the CPU" if gpu.get("integrated") else ""
                i["detail"] = (f"{gpu.get('name', 'GPU')}, {gpu.get('total_mb', 0) / 1024:.1f} GB{shared}: test passed at "
                               f"{gpu.get('tested_at', 'start')}; not tested again while the CPU is chosen")
            items.append(i)
    elif not want_gpu and torch_ok and not rep.get("cuda_build"):  # no GPU to choose: say why, not "choose it"
        gpu = {"ok": False, "reason": cpu_build_reason()}
        add("gpu", "GPU", "off", gpu["reason"], cpu_build_hint())
    elif not want_gpu:
        add("gpu", "GPU", "off", "not tested: the CPU was chosen", gpu_off_hint or "Choose the GPU in AI settings to test it.")

    total, avail = memory_gb()
    have = None if avail is None else avail + own_gb
    used = gpu if want_gpu else None  # the device SAM 2 is to run on: with the CPU chosen, the GPU's figures do not apply
    rec = recommend(usable, used, have, trial)
    if used and used.get("ok"):
        ck = checkpoint if checkpoint in usable else rec
        if ck and gpu.get("integrated"):
            if _size(ck) not in ("tiny", "small"):
                add("gpumem", "GPU memory", "warn", f"{Path(ck).name} on a GPU that shares {gpu['total_mb'] / 1024:.1f} GB "
                    "with the CPU fine-tunes close to the limit", "Use the tiny or small checkpoint.")
        elif ck:
            label_ok, _ = fits(ck, gpu)
            if not label_ok:
                add("gpumem", "GPU memory", "warn", f"{gpu['total_mb'] / 1024:.1f} GB may not hold {Path(ck).name}",
                    f"Choose {Path(rec).name if rec else 'a smaller checkpoint'} or the CPU in AI settings.")
            elif objects_per_step(gpu["total_mb"], False) == 2:
                add("gpumem", "GPU memory", "ok", f"{gpu['total_mb'] / 1024:.1f} GB: under {SMALL_GPU_GB} GB, fine-tuning "
                    "trains 2 objects per step to fit")
        if gpu.get("free_mb") is not None and gpu.get("total_mb") and gpu["free_mb"] < 0.5 * gpu["total_mb"] \
                and not gpu.get("integrated") and not gpu.get("in_use"):
            add("gpufree", "GPU in use", "warn", f"only {gpu['free_mb'] / 1024:.1f} of {gpu['total_mb'] / 1024:.1f} GB "
                "free: another program is using the GPU", "Close it (another SemiLabel, a training run, a game).")

    if total is not None:  # what the checkpoint about to be used needs, not a share of the total
        ck = next((c for c in usable if checkpoint and Path(c).name == Path(checkpoint).name), rec)
        kind = memory_kind(used)
        need, size = ram_need_gb(ck, kind), _size(ck) if ck else None
        head = f"{total:.1f} GB, {avail:.1f} GB free" + (f" + {own_gb:.1f} GB held by SemiLabel" if own_gb >= 0.1 else "")
        adv = memory_advice(ck, usable, kind, have)
        if total < MIN_RAM_GB:
            add("ram", "Memory", "warn", head, f"With less than {MIN_RAM_GB} GB, use the tiny checkpoint and close other programs.")
        elif adv:
            add("ram", "Memory", "warn", f"{head}: {size} needs about {need:.1f} GB while fine-tuning "
                f"plus {RAM_MARGIN_GB:.1f} GB to spare ({need + RAM_MARGIN_GB:.1f} GB)", memory_fix(adv))
        else:
            add("ram", "Memory", "ok", head + (f": enough for {size} (about {need:.1f} GB while fine-tuning)" if need else ""))
    if project_root is not None:
        root = Path(project_root).resolve()
        while not root.exists() and root != root.parent:
            root = root.parent
        free = shutil.disk_usage(root).free / 2**30
        st = "ok" if free >= 2 else "warn" if free >= 0.2 else "fail"
        add("disk", "Disk", st, f"{free:.1f} GB free on {root.anchor or root}",
            "" if st == "ok" else "Free some space: labels, exports and fine-tuned models are saved here.")

    blocking = [i for i in items if i["status"] == "fail" and i["key"] in ("python", "torch", "numpy", "cpu", "sam2")]
    fails = sum(i["status"] == "fail" for i in items)
    ai = not blocking and bool(usable) and torch_ok
    reason = None
    if not ai:
        first = blocking[0] if blocking else next((i for i in items if i["key"] == "checkpoint"), None)
        reason = f"system check: {first['label']}: {first['detail']}" + (f". {first['fix']}" if first and first["fix"] else "") if first else "system check failed"
    return {"items": items, "ai": ai, "ai_reason": reason, "gpu": gpu, "recommended": Path(rec).name if rec else None,
            "probe": dict(rep),   # with the GPU's details, so that a refresh can show its line again
            "seconds": round(time.time() - t0, 1), "checked": time.strftime("%Y-%m-%d %H:%M:%S"),
            "problems": sum(i["status"] in ("warn", "fail") for i in items), "fails": fails,
            "on_cpu": not (want_gpu and bool(gpu) and bool(gpu.get("ok")))}


MARK = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL", "off": "--  "}


def report_lines(rep: dict, fixes: bool = False) -> list[str]:
    out = [f"System check ({rep['seconds']:.1f} s):"]
    good = [i["detail"].split(" (")[0] for i in rep["items"] if i["key"] == "checkpoint" and i["status"] == "ok"]
    for i in rep["items"]:
        if i["key"] == "checkpoint" and i["status"] == "ok":
            if i["detail"].startswith(good[0]):  # all good checkpoints on one line
                out.append(f"  {MARK['ok']}  Checkpoints: {', '.join(good)}")
            continue
        out.append(f"  {MARK[i['status']]}  {i['label']}: {i['detail']}")
        if fixes and i["fix"] and i["status"] != "ok":
            out.append(f"        -> {i['fix']}")
    if not rep["ai"]:
        out.append("  => SAM 2 stays off; the Polygon and Brush tools work.")
    elif rep.get("on_cpu", bool(rep["gpu"] and not rep["gpu"]["ok"])):
        out.append("  => SAM 2 runs on the CPU.")
    return out


def main_check(project: str | None = None, gpu_trial: bool = False, device: str | None = None) -> int:
    """semilabel --check: print the report with what to do, exit 0 when nothing failed. With a GPU that
    passed, the GPU trial runs too the first time (or with --gpu-trial): it decides between GPU and CPU."""
    from . import gputrial
    on_cpu = device == "cpu" and not gpu_trial  # --device cpu: the GPU is not opened at all, nor tried
    failed = None if gpu_trial else gputrial.still_failed()  # a GPU found unsafe stays closed (--gpu-trial opens it)
    hint = ("Run semilabel --check --gpu-trial to try it again." if failed else
            "Run semilabel --check without --device cpu to test it.")
    rep = run_check(project or ".", want_gpu=not failed and not on_cpu, gpu_off_hint=hint)
    print("\n".join(report_lines(rep, fixes=True)))
    usable = usable_checkpoints()
    trial = gputrial.obtain(rep, usable, force=gpu_trial) or failed
    if trial and not trial.get("device"):
        print(f"  note: {trial['reason']}")
        trial = None
    if trial:
        it = gputrial.item(trial)
        print(f"  {MARK[it['status']]}  GPU trial: {it['detail']}" + (f"\n        -> {it['fix']}" if it["fix"] else ""))
    on_gpu = bool((rep["gpu"] or {}).get("ok")) and not (trial and trial["device"] == "cpu")
    have = memory_have_gb()
    if rep["recommended"] and rep["ai"]:
        rec = Path(recommend(usable, rep["gpu"] if on_gpu else None, have, trial) or rep["recommended"]).name
        print(f"  Best of the downloaded checkpoints: {rec} on the {'GPU' if on_gpu else 'CPU'}")
    if not any(i["status"] == "fail" and i["key"] in BLOCKING for i in rep["items"]):  # SAM 2 can run: which file
        dl = better_download(usable, rep["gpu"] if on_gpu else None, have, trial)
        if dl:
            print("  " + download_line(dl))
    return 1 if any(i["status"] == "fail" for i in rep["items"]) else 0

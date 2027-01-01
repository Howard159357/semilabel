"""The GPU trial: the first time SemiLabel is to use a GPU on a computer, try it the way labelling uses it.

The system check's GPU test is short (a matrix product, a convolution, one allocation). On a laptop with
a GTX 1050 Ti it passed every time, yet the display driver reset (and three times the computer stopped
with VIDEO_TDR_FAILURE) after the GPU had been used for a while and its memory was handed back. So
before SAM 2 is first loaded on a GPU, a separate Python process does what a session does, on small
synthetic images: load the smallest checkpoint, read images, click, fine-tune a few steps, then free the
memory and exit. The same is timed on the CPU. Then:

- the display driver reset during the trial (Windows system log; the kernel log on Linux), the trial did
  not finish, or it failed: SAM 2 runs on the CPU;
- the GPU is not clearly faster than the CPU (under MIN_SPEEDUP per labelled image): the CPU, which is
  enough and avoids the GPU's risks;
- else the GPU.

Then, on a GPU that passed, the larger checkpoints that are downloaded are tried the same way, one size at a
time (small, base_plus, large), on the GPU only. The first that fails, runs out of memory, leaves too little
room or labels too slowly stops it: the largest that passed is the one to use (a GPU that shares its memory
with the CPU, such as a Jetson, tries no further than small). A checkpoint downloaded later is tried at the
next start or check.

The result is kept per computer in ~/.semilabel/gpu_trial.json and used at every start. The trial runs
again when the GPU, its driver or PyTorch changes, or with --gpu-trial. It never runs when the CPU was
chosen (--device cpu, or the CPU in AI settings), so the GPU is never opened then.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRIAL_VERSION = 3     # 2: larger checkpoints are tried too; 3: clicks are timed without the focus pass
TRIAL_TIMEOUT = 300   # seconds for each half; a first CUDA start on a slow disk can take a minute
MIN_SPEEDUP = 2.0     # the GPU must label at least this much faster than the CPU to be worth its risks
CLICKS_PER_IMAGE = 3  # what "per labelled image" means: one read and this many clicks
IMAGES = {"cuda": 3, "cpu": 2}  # images read in each half: the CPU half needs only one timed read after the warm-up
STEPS = 20            # fine-tuning steps in the GPU half
SETTLE_S = 3.0        # a driver reset is logged a moment after it happens
STEP_IMAGES = 2       # images read when a larger checkpoint is tried
STEP_MAX_S = 1.5      # a larger checkpoint must label an image (one read, CLICKS_PER_IMAGE clicks) within this
CONTEXT_MB = 700      # GPU memory PyTorch holds beside the tensors (CUDA context), not in peak_mb
HEADROOM = 1.25       # fine-tuning in the page uses more crops than the trial: its peak times this must fit
SHARED_MAX = ("tiny", "small")  # on a GPU that shares memory with the CPU: no larger checkpoint is tried

_CHILD = r'''
import json, sys, time
dev, ckpt, train, n_img = sys.argv[1], sys.argv[2], sys.argv[3] == "1", int(sys.argv[4])
r = {"device": dev}
def say(step):
    print("SEMILABEL_STEP " + step, flush=True)
def done():
    print("SEMILABEL_TRIAL " + json.dumps(r), flush=True)
def sync():  # GPU work is queued: wait for it, or the time is only the queueing
    if dev == "cuda":
        torch.cuda.synchronize()
say("import")
import numpy as np, torch
if dev == "cuda":  # how much of the GPU other programs hold: printed at once, so a failure later still has it
    f, tot = torch.cuda.mem_get_info()
    r["free_mb"], r["total_mb"] = round(f / 2**20), round(tot / 2**20)
    print("SEMILABEL_FREE " + json.dumps({"free_mb": r["free_mb"], "total_mb": r["total_mb"]}), flush=True)
from semilabel.engine import Engine, trim_memory
from semilabel.synth import make_sample
rng = np.random.default_rng(0)
samples = [make_sample(rng, 512) for _ in range(n_img)]
samples = [(np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img, gt) for img, gt in samples]  # RGB, as loaded
say("load")
t = time.perf_counter()
eng = Engine(ckpt, None, dev)
r["load_s"] = round(time.perf_counter() - t, 3)
reads, clicks, focused = [], [], []
for i, (img, gt) in enumerate(samples):
    say(f"read {i + 1}")
    t = time.perf_counter()
    eng.embed(f"trial{i}", image=img)
    sync()
    reads.append(time.perf_counter() - t)
    ys, xs = np.nonzero(gt)
    for k in range(4):  # the first click pays for warm-up and is not counted; the last runs the focus pass on a GPU
        say(f"click {i + 1}")
        j = int(rng.integers(len(xs))) if len(xs) else 0
        pt = [[float(xs[j]), float(ys[j]), 1]] if len(xs) else [[256.0, 256.0, 1]]
        t = time.perf_counter()
        # the focus pass (a second look at a small mask) costs the same with every checkpoint and runs only for
        # some masks: timed apart, or the click time says how often it ran, not how fast the checkpoint is
        focus = k == 3 and dev != "cpu"
        out = eng.predict(f"trial{i}", lambda img=img: img, pt, focus=focus)
        sync()
        if focus and out.get("focus"):  # the pass ran (it does only for a small mask): else an ordinary click
            focused.append(time.perf_counter() - t)
        elif k:
            clicks.append(time.perf_counter() - t)
r["read_s"] = round(sorted(reads[1:])[0] if len(reads) > 1 else reads[0], 3)  # the first read includes warm-up
r["click_s"] = round(float(np.median(clicks)), 4)
if focused:
    r["focus_click_s"] = round(float(np.median(focused)), 4)
if train:
    from semilabel.finetune import FinetuneConfig, default_objects_per_step, finetune
    say("fine-tune")
    data = [(img, [gt == c for c in np.unique(gt) if c]) for img, gt in samples]
    cfg = FinetuneConfig(steps=__STEPS__, flip_views=2, crops_per_object=1, max_crops=6,
                         objects_per_step=default_objects_per_step(eng.device),
                         memory_retries=0)  # the trial measures whether it fits: running out of memory must show
    t = time.perf_counter()
    dec, info = finetune(eng, data, cfg)
    r["train_s"] = round(time.perf_counter() - t, 2)
    r["train_steps"] = cfg.steps
    del dec
if dev == "cuda":
    r["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
say("free memory")
eng.close()
del eng
trim_memory()
if dev == "cuda":
    torch.cuda.synchronize()
    torch.cuda.empty_cache()   # what a switch to the CPU or the end of a session does: when the 1050 Ti reset
    torch.cuda.synchronize()
    time.sleep(2)              # still alive while a reset caused by freeing would happen
say("exit")
r["ok"] = True
done()
'''.replace("__STEPS__", str(STEPS))


def trial_path() -> Path:
    return Path(os.environ.get("SEMILABEL_HOME") or Path.home() / ".semilabel") / "gpu_trial.json"


def driver_version() -> str | None:
    """The NVIDIA driver's version from nvidia-smi, if there is one (a Jetson has none: None)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=15).stdout.strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def machine_key(gpu: dict, torch_version: str | None, driver: str | None) -> dict:
    """What the trial's result depends on: another GPU, driver or PyTorch means trying again."""
    return {"gpu": gpu.get("name"), "total_mb": gpu.get("total_mb"), "torch": torch_version, "driver": driver,
            "version": TRIAL_VERSION}


def remembered(key: dict) -> dict | None:
    """The last trial on this computer, if it was made with the same GPU, driver and PyTorch."""
    try:
        data = json.loads(trial_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("key") == key else None


def last() -> dict | None:
    """The last trial on this computer, whatever it was made with (for the system check's line)."""
    try:
        data = json.loads(trial_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save(result: dict) -> None:
    p = trial_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
        tmp.replace(p)
    except OSError as exc:  # a read-only home: the trial runs again next time, nothing else changes
        print(f"note: could not keep the GPU trial's result in {p} ({exc})", flush=True)


def _run_half(device: str, checkpoint: str, train: bool, timeout: float, n_img: int | None = None) -> dict:
    """One child process; returns its report, or {"ok": False, "error": ..., "stuck_at": ...}."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # the CPU half never opens the GPU
    root = str(Path(__file__).resolve().parent.parent)  # SemiLabel importable even when not installed
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.time()
    try:
        done = subprocess.run([sys.executable, "-c", _CHILD, device, checkpoint, "1" if train else "0",
                               str(n_img or IMAGES.get(device, 3))],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
        out, err, hung = done.stdout, done.stderr, False
    except subprocess.TimeoutExpired as exc:
        dec = lambda b: b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")  # noqa: E731
        out, err, hung = dec(exc.stdout), dec(exc.stderr), True
    except OSError as exc:
        return {"ok": False, "error": f"could not start Python ({exc})"}
    return _read_half(out, err, hung, timeout, time.time() - t0)


def _read_half(out: str, err: str, hung: bool, timeout: float, seconds: float) -> dict:
    """What the child printed, as a report. The marker lengths come from the markers themselves."""
    step, free_tag, trial = "SEMILABEL_STEP ", "SEMILABEL_FREE ", "SEMILABEL_TRIAL "
    steps = [ln[len(step):] for ln in out.splitlines() if ln.startswith(step)]
    free = {}
    for ln in out.splitlines():
        if ln.startswith(free_tag):
            free = json.loads(ln[len(free_tag):])
        if ln.startswith(trial):
            rep = json.loads(ln[len(trial):])
            rep["seconds"] = round(seconds, 1)
            return rep
    where = steps[-1] if steps else "start"
    if hung:
        return {"ok": False, "stuck_at": where, "hung": True, **free,
                "error": f"did not finish within {timeout:.0f} s (stopped at: {where})"}
    tail = [ln for ln in err.strip().splitlines() if ln.strip()]
    return {"ok": False, "stuck_at": where, **free, "error": f"failed at {where}: " + (tail[-1][:300] if tail else "no message")}


def is_oom(err: str | None) -> bool:
    """An error that means the GPU ran out of memory. A Jetson does not say so: the allocation fails in NvMap and
    PyTorch then stops at an internal NVML check."""
    e = (err or "").lower()
    return ("out of memory" in e or "nvml_success == r" in e or "nvmapmemalloc" in e
            or "cublas_status_alloc_failed" in e)  # cuBLAS could not get memory for its handle


def _busy(half: dict) -> bool:
    """Other programs held much of the GPU when this half started (a model of their own, a game...)."""
    f, tot = half.get("free_mb"), half.get("total_mb")
    return bool(f and tot and tot - f > max(1536, 0.15 * tot))


def _held(half: dict) -> str:
    """' while other programs held X GB of its Y GB', or ''."""
    if not _busy(half):
        return ""
    return f" while other programs held {(half['total_mb'] - half['free_mb']) / 1024:.1f} GB of its {half['total_mb'] / 1024:.1f} GB"


def gpu_free_mb(shared: bool = False) -> float | None:
    """Free GPU memory now, MB, without opening the GPU (nvidia-smi; the free RAM on a GPU that shares it)."""
    if shared:
        from .envcheck import memory_gb
        free = memory_gb()[1]
        return None if free is None else free * 1024
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=15).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _freed(half_or_step: dict, now_mb: float | None) -> bool:
    """A failure for lack of memory while other programs held the GPU, and now at least 1 GB more is free."""
    then = half_or_step.get("free_mb")
    return bool(half_or_step.get("busy") and then is not None and now_mb is not None and now_mb >= then + 1024)


def smaller_sizes(name: str | None) -> list[str]:
    """The sizes smaller than this checkpoint's: what to download when it does not fit."""
    from .envcheck import SIZES, _size
    s = _size(name or "")
    return list(SIZES[:SIZES.index(s)]) if s in SIZES else []


def memory_fix(t: dict) -> str:
    """What to do when a trial ran out of memory."""
    if t.get("busy"):
        return "Close the programs that use the GPU, then run semilabel --check --gpu-trial (or just start SemiLabel)."
    smaller = smaller_sizes(t.get("checkpoint"))
    if smaller:
        return (f"Download a smaller checkpoint ({' or '.join(smaller)}, README, Manual install step 3); "
                "it is tried at the next start.")
    return "Even the smallest checkpoint does not fit this GPU: use the CPU."



def driver_resets(since: float) -> int | None:
    """Display-driver resets logged since ``since`` (epoch seconds); None if the log cannot be read here.
    Windows: nvlddmkm events and Display 4101 ("display driver stopped responding and has recovered") in
    the System log, readable without administrator rights. Linux: NVIDIA Xid errors in the kernel log."""
    if sys.platform == "win32":
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(since))
        query = (f"*[System[(Provider[@Name='nvlddmkm'] or (Provider[@Name='Display'] and EventID=4101)) "
                 f"and TimeCreated[@SystemTime>='{stamp}']]]")
        try:
            done = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/f:xml"], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.count("<Event ") if done.returncode == 0 else None
    if sys.platform.startswith("linux") and shutil.which("journalctl"):
        try:
            done = subprocess.run(["journalctl", "-k", "-q", "--no-pager", "-o", "cat", "--since", f"@{int(since)}"],
                                  capture_output=True, text=True, errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode != 0:
            return None
        return sum(bool(re.search(r"NVRM: Xid|nvgpu.*(timeout|error)", ln, re.I)) for ln in done.stdout.splitlines())
    return None


def decide(gpu_half: dict, cpu_half: dict | None, resets: int | None) -> dict:
    """The device to use and why, from the two halves and the driver log."""
    if resets:
        return {"device": "cpu", "status": "fail",
                "reason": f"the display driver reset {resets} time{'s' if resets > 1 else ''} during the GPU trial"}
    if not gpu_half.get("ok") and is_oom(gpu_half.get("error")):
        # the checkpoint is too large for this GPU (or others held it), which is not the GPU's fault: not closed for good
        return {"device": "cpu", "status": "memory", "busy": _busy(gpu_half),
                "reason": "the GPU ran out of memory with this checkpoint" + _held(gpu_half)}
    if not gpu_half.get("ok"):
        return {"device": "cpu", "status": "fail", "reason": f"the GPU trial {gpu_half.get('error', 'failed')}"}
    if not cpu_half or not cpu_half.get("ok"):  # the CPU half failed: nothing to compare, the GPU worked
        return {"device": "cuda", "status": "ok", "speedup": None, "reason": "the GPU worked (the CPU was not timed)"}
    per = lambda h: h["read_s"] + CLICKS_PER_IMAGE * h["click_s"]  # noqa: E731
    speedup = per(cpu_half) / max(per(gpu_half), 1e-6)
    if speedup < MIN_SPEEDUP:
        return {"device": "cpu", "status": "slow", "speedup": round(speedup, 1),
                "reason": f"the GPU labels only {speedup:.1f}x faster than the CPU here"}
    return {"device": "cuda", "status": "ok", "speedup": round(speedup, 1),
            "reason": f"the GPU labels {speedup:.1f}x faster than the CPU" +
                      ("" if resets is not None else " (the driver log could not be read here)")}


def why(key: dict, forced: bool = False) -> str:
    """Why the trial runs now, for its first line."""
    if forced:
        return "asked for with --gpu-trial"
    prev = last()
    if prev and prev.get("key") == key and prev.get("status") == "memory":
        return "trying again after the GPU ran out of memory"
    if prev and prev.get("key") and prev["key"] != key:
        if {k: v for k, v in prev["key"].items() if k != "version"} == {k: v for k, v in key.items() if k != "version"}:
            return "this version of SemiLabel runs the trial differently from the last one"
        return "the GPU, its driver or PyTorch changed since the last trial"
    return "first start on this GPU"


def run_trial(checkpoint: str, key: dict, timeout: float = TRIAL_TIMEOUT, say=print, forced: bool = False,
              larger: list[str] = (), gpu: dict | None = None) -> dict:
    """Both halves, the driver log, the decision; then, on a GPU that passed, the ``larger`` checkpoints
    one by one (step_up). Kept for the next start."""
    from .envcheck import _size
    say(f"GPU trial ({why(key, forced)}): SAM 2 {Path(checkpoint).name} reads, clicks and fine-tunes "
        f"{STEPS} steps on the GPU, then on the CPU for comparison" +
        (", then the larger checkpoints downloaded, one by one on the GPU" if larger else "") +
        ". " + ("Half a minute to two minutes" if _size(checkpoint) in ("tiny", "small") else
                "A few minutes (the CPU part is slow with this checkpoint; a smaller one is quicker)") +
        (", about half a minute more for each larger one" if larger else "") +
        "; the result is kept for the next starts.")
    since = time.time() - 1
    gpu_half = _run_half("cuda", checkpoint, True, timeout)
    time.sleep(SETTLE_S)
    resets = driver_resets(since)
    cpu_half = None
    if not resets:  # a failure on the GPU is only the GPU's if the same steps work on the CPU
        cpu_half = _run_half("cpu", checkpoint, not gpu_half.get("ok"), timeout)
    if not resets and not gpu_half.get("ok") and not (cpu_half or {}).get("ok"):
        # the trial itself does not work here (a broken install, a damaged checkpoint): no verdict on the GPU,
        # nothing kept, the system check's result stands and the trial runs again next time
        return {"device": None, "status": "none", "reason": f"the GPU trial could not run: {gpu_half.get('error')}",
                "key": key, "gpu_half": gpu_half, "cpu_half": cpu_half, "resets": resets}
    d = decide(gpu_half, cpu_half, resets)
    if d["status"] == "memory":
        d["reason"] = f"the GPU ran out of memory with {Path(checkpoint).name}" + _held(gpu_half)
    result = dict(d, key=key, checkpoint=Path(checkpoint).name, best=Path(checkpoint).name, gpu_half=gpu_half,
                  cpu_half=cpu_half, resets=resets, shared=bool((gpu or {}).get("integrated")),
                  when=time.strftime("%Y-%m-%d %H:%M"))
    save(result)
    if result["device"] == "cuda" and larger:
        step_up(result, list(larger), gpu or {}, timeout, say)
    return result


def _step_verdict(half: dict, total_mb: float | None) -> tuple[bool, str]:
    """(passed, why) for one larger checkpoint tried on the GPU."""
    if not half.get("ok"):
        err = half.get("error") or "failed"
        return False, "the GPU ran out of memory" + _held(half) if is_oom(err) else err
    per = half["read_s"] + CLICKS_PER_IMAGE * half["click_s"]
    if per > STEP_MAX_S:
        return False, f"too slow: {per:.1f} s per labelled image (limit {STEP_MAX_S:.1f} s)"
    need = half.get("peak_mb", 0) * HEADROOM + CONTEXT_MB
    if total_mb and need > total_mb:
        return False, f"too little room: fine-tuning would need about {need / 1024:.1f} GB of {total_mb / 1024:.1f} GB"
    return True, f"{per:.2f} s per labelled image, fine-tuning peak {half.get('peak_mb', 0) / 1024:.1f} GB"


def step_up(t: dict, larger: list[str], gpu: dict, timeout: float = TRIAL_TIMEOUT, say=print) -> dict:
    """Try ``larger`` checkpoints on the GPU, smallest first, the way the trial did; stop at the first that
    fails, runs out of memory, leaves too little room or labels too slowly. ``t["best"]`` becomes the largest
    that passed. A driver reset turns the whole trial into a failure: SAM 2 runs on the CPU. Kept."""
    from .envcheck import _rank, _size
    steps = t.setdefault("steps", [])
    shared = t.get("shared") or bool(gpu.get("integrated"))
    for ck in sorted((c for c in larger if _rank(c) >= 0), key=_rank):
        size = _size(ck)
        if shared and size not in SHARED_MAX:
            break
        say(f"  trying {size} on the GPU ...")
        since = time.time() - 1
        half = _run_half("cuda", ck, True, timeout, STEP_IMAGES)
        time.sleep(SETTLE_S)
        resets = driver_resets(since)
        steps[:] = [s for s in steps if s.get("size") != size]  # a size tried again: only its latest result counts
        if resets or half.get("hung"):  # the GPU itself misbehaved, as in the first part of the trial
            what = (f"the display driver reset {resets} time{'s' if resets > 1 else ''}" if resets else
                    f"the GPU {half['error']}")
            steps.append({"size": size, "name": Path(ck).name, "ok": False, "reason": what})
            t.update(device="cpu", status="fail", reason=f"{what} during the GPU trial with {size}")
            say(f"    {size}: {what}: SAM 2 runs on the CPU")
            break
        ok, why_ = _step_verdict(half, gpu.get("total_mb") or (t.get("key") or {}).get("total_mb"))
        steps.append({"size": size, "name": Path(ck).name, "ok": ok, "reason": why_,
                      "busy": not ok and "out of memory" in why_ and _busy(half), "free_mb": half.get("free_mb"),
                      **{k: half.get(k) for k in ("read_s", "click_s", "train_s", "peak_mb")}})
        say(f"    {size}: {'passed' if ok else 'stopped'}: {why_}")
        if not ok:
            break
    passed = [t.get("checkpoint") or ""] + [s["name"] for s in steps if s.get("ok")]
    t["best"] = max(passed, key=_rank)
    t["when"] = time.strftime("%Y-%m-%d %H:%M")
    save(t)
    return t


def untried(t: dict | None, usable: list[str], now_free: float | None = None) -> list[str]:
    """On a GPU that passed: the downloaded checkpoints larger than the largest that passed and smaller than
    the smallest that failed, not tried yet (downloaded after the trial), plus a size that ran out of memory
    while other programs held the GPU, once at least 1 GB more is free (``now_free``, MB)."""
    from .envcheck import SIZES, _rank, _size
    if not t or t.get("device") != "cuda":
        return []
    steps = {s.get("size"): s for s in t.get("steps", [])}
    again = {z for z, s in steps.items() if not s.get("ok") and _freed(s, now_free)}
    stops = [SIZES.index(z) for z, s in steps.items() if not s.get("ok") and z in SIZES and z not in again]
    best, cap = _rank(t.get("best") or t.get("checkpoint") or ""), min(stops, default=len(SIZES))
    return [c for c in usable if best < _rank(c) < cap and not (t.get("shared") and _size(c) not in SHARED_MAX)
            and (_size(c) not in steps or _size(c) in again)]


def cap_rank(t: dict | None) -> int | None:
    """The rank (envcheck._rank) of the smallest size that did not pass the trial, or None. A trial that ran out
    of memory with its first checkpoint caps at that one."""
    from .envcheck import SIZES, _rank
    failed = [SIZES.index(s["size"]) for s in (t or {}).get("steps", []) if not s.get("ok") and s.get("size") in SIZES]
    if (t or {}).get("status") == "memory" and _rank(t.get("checkpoint") or "") >= 0:
        failed.append(_rank(t["checkpoint"]))
    return min(failed) if failed else None


def _has_busy(t: dict | None) -> bool:
    return bool(t) and (bool(t.get("busy")) or any(s.get("busy") for s in t.get("steps", [])))


def pending(kept: dict | None, key: dict | None, usable: list[str]) -> str | None:
    """What obtain() would run: "new" (a whole trial), "step" (larger checkpoints only) or None (nothing)."""
    from .envcheck import _rank
    if key is not None:
        return "new" if trial_checkpoint(usable) else None
    if not kept:
        return None
    now = gpu_free_mb(bool(kept.get("shared"))) if _has_busy(kept) else None
    if kept.get("status") == "memory":  # a smaller checkpoint downloaded since, or the GPU no longer as full
        smaller = [c for c in usable if 0 <= _rank(c) < _rank(kept.get("checkpoint") or "")]
        return "new" if smaller or _freed(dict(kept.get("gpu_half") or {}, busy=kept.get("busy")), now) else None
    return "step" if untried(kept, usable, now) else None


def obtain(rep: dict, usable: list[str], force: bool = False, say=print,
           known: tuple[dict | None, dict | None] | None = None) -> dict | None:
    """_obtain, but an unexpected error in the trial itself does not stop SemiLabel: it comes back as a
    trial that could not run (device None), and the error is named."""
    try:
        return _obtain(rep, usable, force, say, known)
    except Exception as e:  # noqa: BLE001 - the trial is a precaution; a fault in it must not block labelling
        return {"device": None, "reason": f"the GPU trial stopped with an error of its own ({type(e).__name__}: "
                                          f"{str(e)[:120]}), so the GPU is used without it"}


def _obtain(rep: dict, usable: list[str], force: bool = False, say=print,
            known: tuple[dict | None, dict | None] | None = None) -> dict | None:
    """The trial for this computer: the one kept (extended by checkpoints downloaded since), or a new one
    when none applies yet; None when no trial applies (no GPU passed) or no checkpoint is there. A trial
    that could not run comes back with device None. ``known``: what needed() just returned, so it is not asked twice."""
    kept, key = known or needed(rep, force)
    gpu = rep.get("gpu") or {}
    mode = pending(kept, key, usable)
    if mode == "new":
        ck = trial_checkpoint(usable)
        return run_trial(ck, key or kept["key"], say=say, forced=force, gpu=gpu,
                         larger=[c for c in usable if Path(c).name != Path(ck).name])
    if mode == "step":
        now = gpu_free_mb(bool(kept.get("shared"))) if _has_busy(kept) else None
        say("GPU trial: trying the larger checkpoints not tried yet, one by one on the GPU.")
        return step_up(kept, untried(kept, usable, now), gpu, say=say)
    return kept


def summary(t: dict) -> str:
    """One line for the terminal and the system check."""
    g, c = t.get("gpu_half") or {}, t.get("cpu_half") or {}
    times = ""
    if g.get("ok") and c.get("ok"):
        times = (f" (new image {g['read_s']:.2f} s vs {c['read_s']:.2f} s, click {g['click_s'] * 1000:.0f} vs "
                 f"{c['click_s'] * 1000:.0f} ms)")
    used = "SAM 2 runs on the GPU" if t["device"] == "cuda" else "SAM 2 runs on the CPU"
    if t.get("status") == "slow":
        used += ", which is enough; the GPU can still be chosen in AI settings"
    steps = ""
    if t.get("steps") and t["device"] == "cuda":
        stop = next((s for s in t["steps"] if not s.get("ok")), None)
        steps = f"; largest checkpoint that passed: {t.get('best')}" + (f" ({stop['size']} stopped: {stop['reason']})" if stop else "")
    return f"{t['reason']}{times}: {used}{steps} (trial of {t.get('when', '?')})"


def item(t: dict) -> dict:
    """The system check's line for the last trial."""
    status = {"fail": "fail", "memory": "warn"}.get(t.get("status"), "ok")  # a CPU chosen for speed is no problem
    fix = ("Keep SAM 2 on the CPU. After a driver update, start SemiLabel once with --gpu-trial to try the GPU "
           "again." if status == "fail" else memory_fix(t) if status == "warn" else "")
    return {"key": "trial", "label": "GPU trial", "status": status, "detail": summary(t), "fix": fix}


def needed(rep: dict, force: bool = False) -> tuple[dict | None, dict | None]:
    """(the trial kept for this computer, or None; the key to run one with, or None when no trial applies:
    the GPU did not pass the system check, or nothing can run). ``force``: --gpu-trial, run it again."""
    gpu = rep.get("gpu") or {}
    if not rep.get("ai") or not gpu.get("ok"):
        return None, None
    key = machine_key(gpu, (rep.get("probe") or {}).get("torch"), driver_version())
    kept = None if force else remembered(key)
    return kept, (None if kept else key)


def trial_checkpoint(usable: list[str]) -> str | None:
    """The smallest checkpoint: the trial is about the GPU, not the model, and should be short. A file whose
    size cannot be told from its name comes last."""
    from .checkpoints import size_rank
    return sorted(usable, key=size_rank)[0] if usable else None


def start_device(explicit: str | None, saved: str | None, trial: dict | None) -> tuple[str | None, str | None]:
    """(the device to start on, None for the usual choice; a note to print). --device wins; a failed trial
    wins over a GPU remembered in AI settings; a GPU that is only slightly faster gives way to the CPU
    unless the GPU was chosen in AI settings."""
    if not trial or not trial.get("device") or explicit == "cpu" or trial["device"] != "cpu":
        return None, None
    if explicit == "cuda":
        return None, f"--device cuda: the GPU is used, although the GPU trial chose the CPU ({trial['reason']})"
    if trial["status"] in ("fail", "memory") or saved != "cuda":
        return "cpu", f"{trial['reason']}: SAM 2 runs on the CPU. AI settings can still choose the GPU."
    return None, f"the GPU trial found that {trial['reason']}; the GPU is used because it was chosen in AI settings"


def add_item(rep: dict | None, trial: dict | None) -> None:
    """Put the trial's line into a system check report (once), keeping its counts right."""
    if not rep or not trial or not trial.get("device"):
        return
    rep["items"] = [i for i in rep["items"] if i["key"] != "trial"]
    it = item(trial)
    rep["items"].append(it)
    rep["problems"] = sum(i["status"] in ("warn", "fail") for i in rep["items"])
    rep["fails"] = sum(i["status"] == "fail" for i in rep["items"])


def gpu_identity() -> tuple[str | None, str | None]:
    """(GPU name, driver version) from nvidia-smi, which needs no CUDA context; (None, None) without it."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=15).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None, None
    parts = [p.strip() for p in out[0].split(",")] if out else []
    return (parts[0], parts[1]) if len(parts) >= 2 else (None, None)


def still_failed() -> dict | None:
    """The last trial, if it failed and the GPU and its driver are still the same: then SemiLabel does not
    open the GPU at all at start, not even for the system check's short test. A new GPU or driver (as
    nvidia-smi reports them) means the GPU gets tested, and tried, again."""
    t = last()
    if not t or t.get("status") != "fail" or not t.get("device"):
        return None
    if is_oom(t.get("reason")):  # kept by an older version: not the GPU's fault
        return None
    name, driver = gpu_identity()
    key = t.get("key") or {}
    if (name and key.get("gpu") and name != key["gpu"]) or (driver and key.get("driver") and driver != key["driver"]):
        return None
    return t

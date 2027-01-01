"""Install SemiLabel in one go:  python install.py   (python3 on Linux, py on Windows without python)

Standard library only, so it runs with any Python 3.10 or newer before anything else is installed.
It makes a virtual environment in .venv, looks at the computer's NVIDIA GPU (if any), installs the
matching PyTorch build, SemiLabel and SAM 2, downloads a SAM 2.1 checkpoint that fits the computer,
checks the result with `semilabel --check` and makes a small demo project. Everything is installed
into this folder, and running it again continues where it stopped.

    python install.py              # decide everything from this computer
    python install.py --cpu        # never use the GPU (old or unstable graphics driver)
    python install.py --checkpoint small
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TORCH = ["torch>=2.6,<2.12", "torchvision<0.27"]  # SAM 2 does not load with newer PyTorch (README, Manual install)
INDEX = "https://download.pytorch.org/whl/"
JETSON_TORCH = ["torch==2.8.0", "torchvision==0.23.0"]  # the builds tried on JetPack 6.2.1
JETSON_INDEX = "https://pypi.jetson-ai-lab.io/jp6/cu126"
SAM2 = "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"  # the commit SemiLabel was tested with
BUILD_TOOLS = ["pip", "setuptools<82", "wheel"]  # PyTorch 2.11 asks for setuptools below 82
INSTALL = ("python" if os.name == "nt" else "python3") + " install.py"
AGAIN = INSTALL  # the command that repeats this run: main() adds the options it was given, so --cpu is not lost




def is_jetson() -> bool:
    return Path("/etc/nv_tegra_release").exists()


def find_gpu() -> dict | None:
    """The first NVIDIA GPU as nvidia-smi reports it: name, driver version, memory in MiB. None without one."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        name, driver, mem = [x.strip() for x in out[0].split(",")]
        return {"name": name, "driver": driver, "memory_mb": int(float(mem))}
    except Exception:  # noqa: BLE001  no driver, no GPU, or an nvidia-smi that prints something else (a Jetson)
        return None


def choose_index(gpu: dict | None, cpu: bool = False, python: tuple = sys.version_info[:2]) -> str:
    """The PyTorch wheel index for this computer: a CUDA build the installed driver can run, else the CPU build.

    CUDA 12.8 wheels need driver 570 or newer and CUDA 12.6 wheels driver 560 or newer; older drivers get
    CUDA 11.8. GTX 10-series and older cards stay on CUDA 12.6 at most. The CUDA 11.8 builds end at
    PyTorch 2.7, which has no wheels for Python 3.14 or newer: there the CPU build is the one that installs.
    """
    if cpu or not gpu:
        return INDEX + "cpu"
    m = re.match(r"(\d+)", gpu.get("driver") or "")
    driver = int(m.group(1)) if m else 0
    old_card = bool(re.search(r"GTX\s*(1[0-6]|9|7)\d\d|Quadro\s*[KMP]\d|TITAN X", gpu.get("name") or "", re.I))
    if driver >= 570 and not old_card:
        return INDEX + "cu128"
    if driver >= 560:
        return INDEX + "cu126"
    return INDEX + ("cu118" if python < (3, 14) else "cpu")


def choose_checkpoint(gpu: dict | None, cpu: bool = False, jetson: bool = False) -> str:
    """The checkpoint to download: what the README's "Which setup fits my computer?" table says."""
    if jetson and not cpu:
        return "small"
    if cpu or not gpu:
        return "tiny"
    return "large" if gpu.get("memory_mb", 0) >= 5900 else "base_plus"


def more_checkpoints(on_gpu: bool, jetson: bool) -> tuple:
    """Checkpoints worth offering after the install, best first: a Jetson and the CPU stay with the two small ones."""
    if jetson:
        return ("tiny", "small")
    return ("large", "base_plus") if on_gpu else ("small", "tiny")


def checkpoint_lines(size: str, have: list, download: str, more: str) -> tuple:
    """The closing lines about checkpoints, as (before the start lines, after them). `have`: sizes already in the weights folder."""
    out = []
    if size == "none" and have:
        out.append(f"No checkpoint was downloaded (--checkpoint none); the weights folder already holds {', '.join(have)}.")
    elif size == "none":
        out.append("No checkpoint was downloaded (--checkpoint none): SAM 2 needs one in the weights folder, or one named "
                   "with --checkpoint when you start.")
    first = "A checkpoint" if size == "none" and not have else "Another checkpoint later"
    tail = [first + " (tiny, small, base_plus or large; the page's AI settings then lists it):", "", f"    {download} {more}", ""]
    return out, tail


def start_lines(cmd: str, cpu_flag: str, has_demo: bool, root) -> list:
    """The closing lines that say how to start: with the demo project when there is one."""
    amp = ["", "    (in PowerShell, put & in front of a line that starts with a quote)"] if os.name == "nt" and cmd.startswith('"') else []
    browser = ["", "It opens http://127.0.0.1:8765 in your browser. Keep the terminal window open while you label;",
               "Ctrl+C in it stops SemiLabel.", ""]
    if has_demo:
        return [f"Start SemiLabel with the demo project. Type this in a terminal opened in {root}:", "",
                f"    {cmd} demo_project --open{cpu_flag}", *amp, *browser,
                "Your own images: give a new folder name and add the images in the page, for example", "",
                f"    {cmd} my_project --open{cpu_flag}", ""]
    return [f"Start SemiLabel: give a new folder name and add your images in the page. Type this in a terminal opened in {root}:", "",
            f"    {cmd} my_project --open{cpu_flag}", *amp, *browser]


def python_version_of(py: Path) -> str:
    """The version of the environment's Python, or "" when it cannot be asked."""
    try:
        out = subprocess.run([str(py), "-c", "import platform; print(platform.python_version())"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script(venv: Path, name: str) -> str:
    """How to type one of semilabel's commands from this folder, without activating the environment."""
    path = venv / ("Scripts" if os.name == "nt" else "bin") / name
    try:
        path = path.relative_to(ROOT)
    except ValueError:
        pass
    return shown([path])  # quoted when the environment's name has a space


def shown(cmd: list) -> str:
    """A command as it can be pasted into a terminal: arguments with < > or spaces are quoted."""
    parts = [str(c) for c in cmd]
    if os.name != "nt":
        return shlex.join(parts)
    return " ".join(f'"{p}"' if re.search(r'[\s<>&|^]', p) else p for p in parts)


def stop(text: str) -> None:
    sys.exit(f"\ninstall.py stopped: {text}")


def run(cmd: list, what: str, check: bool = True) -> int:
    print(f"\n== {what}\n   $ {shown(cmd)}", flush=True)
    code = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    if code and check:
        stop(f"{what} failed (exit code {code}). The lines above say why; after fixing it, run "
             f"`{AGAIN}` again: finished steps are quick the second time.")
    return code


def quiet(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=ROOT)


def torch_state(py: Path, ask_gpu: bool = True) -> tuple[str, bool]:
    """PyTorch's version and whether it can use a GPU. With ask_gpu False (--cpu) the GPU question is not
    asked at all: asking a CUDA build makes it talk to the graphics driver."""
    code = "import torch; print(torch.__version__, " + ("torch.cuda.is_available())" if ask_gpu else "False)")
    parts = quiet([py, "-c", code]).stdout.split()
    return (parts[0], parts[1] == "True") if len(parts) == 2 else ("", False)


def has_cpu_build(py: Path) -> bool:
    """The PyTorch in this environment was built without CUDA. Asked of PyTorch itself: a CPU build's
    version does not always end in +cpu. False when PyTorch is not installed or does not import."""
    return quiet([py, "-c", "import torch; print(torch.version.cuda)"]).stdout.strip() == "None"


def venv_usable(py: Path) -> bool:
    """The environment has a Python that runs and a pip. A venv made without python3-venv has neither."""
    return py.exists() and quiet([py, "-m", "pip", "--version"]).returncode == 0


def in_use(venv: Path) -> bool:
    """SemiLabel is running from this environment (Windows locks the program file; pip then fails halfway)."""
    exe = venv / "Scripts" / "semilabel.exe"
    if os.name != "nt" or not exe.exists():
        return False
    try:
        with open(exe, "r+b"):
            return False
    except OSError:
        return True


def venv_packages(venv: Path) -> list[str]:
    """Names of the packages installed in the environment, pip and its build tools aside."""
    names = set()
    for info in list(venv.glob("Lib/site-packages/*.dist-info")) + list(venv.glob("lib/python*/site-packages/*.dist-info")):
        name = info.name[:-len(".dist-info")].rsplit("-", 1)[0].lower().replace("_", "-")
        if name not in ("pip", "setuptools", "wheel"):
            names.add(name)
    return sorted(names)


def make_venv(venv: Path, py: Path) -> None:
    if venv_usable(py):
        return
    if venv.exists():
        if any(venv.iterdir()) and not (venv / "pyvenv.cfg").exists():
            stop(f"{venv} exists and is not a virtual environment. Move it away, or name another folder with --venv.")
        try:
            runs = py.exists() and quiet([py, "-c", "import sys"]).returncode == 0
        except OSError:  # a file that is there but is not a program (cut short, or made for another system)
            runs = False
        if runs:  # a Python but no pip: some tools (uv, python -m venv --without-pip) make environments that way
            print(f"\nnote: {venv.name} has no pip; adding it.", flush=True)
            quiet([py, "-m", "ensurepip", "--upgrade"])
            if venv_usable(py):
                return
        have = venv_packages(venv)
        if have:  # somebody's working environment: never deleted
            some = ", ".join(have[:4]) + (f" and {len(have) - 4} more" if len(have) > 4 else "")
            stop(f"{venv} is a virtual environment with packages installed ({some}), but "
                 + ("pip could not be added to it" if runs else "its Python does not run")
                 + ". It is left as it is. " + ("Add pip to it yourself" if runs else "Repair it") + ", or move it away, or name another folder with --venv.")
        print(f"\nnote: {venv.name} has " + ("no pip" if runs else "no Python that runs")
              + " and nothing installed in it; making it again.", flush=True)
        shutil.rmtree(venv, ignore_errors=True)
    code = run([sys.executable, "-m", "venv", venv], f"make the virtual environment {venv.name}", check=False)
    if code or not venv_usable(py):
        shutil.rmtree(venv, ignore_errors=True)
        hint = ("" if os.name == "nt" else
                " On Debian, Ubuntu and Linux Mint the venv module is a package of its own: "
                f"`sudo apt install python3-venv` (or python3.{sys.version_info.minor}-venv).")
        stop(f"Python could not make a virtual environment.{hint} Then run `{AGAIN}` again.")


def main(argv=None) -> None:
    # no shortened options: a message that repeats the options (or leaves --index out) must see their full names
    ap = argparse.ArgumentParser(description="Install SemiLabel, SAM 2 and a checkpoint into .venv in this folder.",
                                 allow_abbrev=False)
    ap.add_argument("--cpu", action="store_true", help="never open the GPU: install the CPU build of PyTorch (a CUDA build already there is kept, unused)")
    ap.add_argument("--checkpoint", default=None, choices=["tiny", "small", "base_plus", "large", "none"],
                    help="which SAM 2.1 checkpoint to download (default: chosen from the GPU's memory)")
    ap.add_argument("--index", default=None, help="PyTorch wheel index URL, to override the one chosen from the driver (with --cpu it only says where "
                         "PyTorch comes from: SemiLabel still runs on the CPU)")
    ap.add_argument("--venv", default=".venv", help="folder of the virtual environment (default: .venv)")
    ap.add_argument("--no-demo", action="store_true", help="do not make the demo project")
    a = ap.parse_args(argv)
    global AGAIN
    given = list(sys.argv[1:] if argv is None else argv)
    AGAIN = INSTALL + (" " + shown(given) if given else "")
    # the same run without --index: with --cpu a new environment then gets the CPU build, whatever index was named
    plain, skip = [], False
    for g in given:
        if not skip and g != "--index" and not g.startswith("--index="):
            plain.append(g)
        skip = g == "--index" and not skip
    cpu_again = INSTALL + (" " + shown(plain) if plain else "")
    ask_gpu = not a.cpu

    if sys.version_info < (3, 10):
        stop(f"SemiLabel needs Python 3.10 or newer; this is {platform.python_version()}. "
             "Install a newer Python (python.org) and run install.py with it.")
    if sys.version_info >= (3, 15):  # tried with 3.10 to 3.14; PyTorch wheels for a newer Python may not exist yet
        print(f"note: SemiLabel was tried with Python 3.10 to 3.14; this is {platform.python_version()}. "
              "If the PyTorch step finds no matching version, run install.py with Python 3.14 or older.\n", flush=True)
    if not shutil.which("git"):
        stop("git was not found. SAM 2 is installed from its GitHub repository, so install git first "
             "(https://git-scm.com/downloads; on Debian, Ubuntu and Linux Mint: sudo apt install git) "
             f"and run `{AGAIN}` again.")

    venv = (ROOT / a.venv).resolve()
    py = venv_python(venv)
    if in_use(venv):
        stop("SemiLabel is still running from this folder. Stop it first (Ctrl+C in its terminal window, "
             f"or close that window), then run `{AGAIN}` again.")

    jetson = is_jetson()
    gpu = None if a.cpu else find_gpu()
    on_jetson_gpu = jetson and not a.cpu
    index = a.index or (JETSON_INDEX if on_jetson_gpu else choose_index(gpu, a.cpu))
    torch_spec = JETSON_TORCH if on_jetson_gpu and not a.index else TORCH
    cuda_build = not index.rstrip("/").endswith("/cpu")
    old_driver = bool(gpu) and not cuda_build and not a.index   # an NVIDIA GPU, but no CUDA build fits it
    size = a.checkpoint or choose_checkpoint(None if old_driver else gpu, a.cpu, jetson)
    print("SemiLabel install")
    print(f"  Python     {platform.python_version()} ({sys.executable})")
    print("  GPU        " + ("not used (--cpu)" if a.cpu else "NVIDIA Jetson (memory shared with the CPU)" if jetson and not gpu
                            else f"{gpu['name']}, {gpu['memory_mb'] / 1024:.0f} GB, driver {gpu['driver']}" if gpu
                            else "no NVIDIA GPU found: SAM 2 will run on the CPU"))
    print(f"  PyTorch    from {index}")
    if a.cpu and a.index:
        print("             (--cpu: a PyTorch already in the environment is kept, and SemiLabel runs on the CPU)")
    print(f"  Checkpoint {size}")
    if old_driver:
        print(f"\nnote: NVIDIA driver {gpu['driver']} is too old for the CUDA builds of PyTorch that exist for Python "
              f"{platform.python_version()}, so the CPU build is installed.\n      To use the GPU, update the driver "
              f"(https://www.nvidia.com/drivers) and run `{AGAIN}` again.")
    need_gb = 9 if cuda_build and not jetson else 3
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    if not py.exists() and free_gb < need_gb:
        stop(f"this install needs about {need_gb} GB of free disk space in {ROOT}; {free_gb:.1f} GB is free.")

    make_venv(venv, py)
    in_venv = python_version_of(py)
    if in_venv and in_venv != platform.python_version():
        print(f"\nnote: {venv.name} was made earlier with Python {in_venv}, and SemiLabel is installed into it. "
              f"The Python named above ({platform.python_version()}) only runs this script.")
    run([py, "-m", "pip", "install", "--upgrade", *BUILD_TOOLS], "update pip and the build tools")

    if on_jetson_gpu:
        run([py, "-m", "pip", "install", "numpy<2"], "NumPy below 2 (the Jetson PyTorch builds need it)")
    have, _ = torch_state(py, False)
    removed = False
    if cuda_build and not jetson and not a.cpu and has_cpu_build(py):
        removed = True
        # pip keeps a PyTorch whose version fits, CPU build or not: take the CPU build out so the CUDA one goes in.
        # Not with --cpu, which is a promise to leave the GPU alone, whatever --index says.
        run([py, "-m", "pip", "uninstall", "-y", "torch", "torchvision"],
            f"remove the CPU build of PyTorch ({have}) to put the CUDA build in its place")
    run([py, "-m", "pip", "install", *torch_spec, "--index-url", index],
        "PyTorch and torchvision" + (" (the largest download: 2 to 4 GB with CUDA)"
                                     if cuda_build and not jetson and (removed or not have) else ""))
    version, cuda = torch_state(py, ask_gpu)
    kept_cuda = a.cpu and bool(version) and not has_cpu_build(py)   # --cpu on an environment with a CUDA build
    if not version:
        stop(f"PyTorch was installed but does not import. Run `{shown([py, '-c', 'import torch'])}` to see the error.")

    run([py, "-m", "pip", "install", "-e", "."], "semilabel")
    if quiet([py, "-c", "import sam2.build_sam"]).returncode == 0:
        print("\n== SAM 2\n   already installed", flush=True)
    else:
        # built against the PyTorch just installed: with build isolation pip would download a second PyTorch for the build
        run([py, "-m", "pip", "install", "--no-build-isolation", SAM2],
            "SAM 2 (it is built here; that takes a few minutes on a Jetson or a slow computer)")
    after, cuda_after = torch_state(py, ask_gpu)
    if after != version and a.cpu and (cuda_build or kept_cuda):
        # putting it back from this index could bring in a CUDA build, which --cpu promises not to do
        print(f"\nnote: PyTorch changed from {version} to {after or 'a build that does not import'} while SAM 2 was "
              "installed. With --cpu it is left as it is; the check below says whether it works.")
    elif after != version:
        print(f"\nnote: PyTorch changed from {version} to {after or 'a build that does not import'} while SAM 2 was "
              "installed; putting the first one back.")
        run([py, "-m", "pip", "install", *torch_spec, "--index-url", index, "--force-reinstall", "--no-deps"], "PyTorch again")
        after, cuda_after = torch_state(py, ask_gpu)
    if a.cpu and after and not has_cpu_build(py):
        print(f"\nnote: this environment has a CUDA build of PyTorch ({after}). --cpu keeps it, to save the download,\n"
              "      and runs SemiLabel on the CPU. Nothing is run on the GPU, and labelling does not ask its driver\n"
              "      anything. Fine-tuning does: a CUDA build counts the GPUs when it trains, even\n"
              "      on the CPU. For a driver that must not be touched at all, delete this environment's folder and run\n"
              f"      `{cpu_again}` again: a new environment gets the CPU build.")
    wanted_gpu = bool(gpu or jetson) and not a.cpu and not old_driver
    if wanted_gpu and not cuda_after:
        print(f"\nnote: PyTorch {after} does not see the GPU, so SemiLabel will run SAM 2 on the CPU. A newer NVIDIA "
              f"driver, or another --index (see pytorch.org), usually fixes it; then run `{AGAIN}` again.")

    if size != "none":
        run([py, "-m", "semilabel.checkpoints", size], f"download the {size} checkpoint")

    on_gpu = cuda_after and not a.cpu
    check = [py, "-m", "semilabel.server", "--check"] + ([] if on_gpu else ["--device", "cpu"])
    code = run(check, "check this computer" + (" (the first time on a GPU includes a trial of a few minutes)" if on_gpu else ""),
               check=False)

    demo = ROOT / "demo_project"
    if not a.no_demo and not demo.exists():
        run([py, "-m", "semilabel.synth", demo, "--n", "24"], "make a demo project with generated images", check=False)

    cpu_flag = " --device cpu" if a.cpu else ""
    cmd = script(venv, "semilabel")
    print("\n" + "=" * 72)
    print("Installed." if code == 0 else "Installed, but the check above did not pass: read its lines marked FAIL or WARN, or the error at its end.")
    print(f"PyTorch {after}, {'GPU' if on_gpu else 'CPU'}; checkpoint: {size}")
    have = [s for s in ("tiny", "small", "base_plus", "large") if (ROOT / "weights" / f"sam2.1_hiera_{s}.pt").is_file()]
    offer = more_checkpoints(on_gpu, jetson)
    more = next((s for s in offer if s != size and s not in have), next(s for s in offer if s != size))
    note, tail = checkpoint_lines(size, have, script(venv, "semilabel-download"), more)
    print("\n".join(note + [""] + start_lines(cmd, cpu_flag, demo.exists(), ROOT) + tail))
    print("If port 8765 is taken, add --port 8766. docs/TUTORIAL.md walks through every screen.")
    sys.exit(0 if code == 0 else 1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(f"\ninstall.py stopped: interrupted. Run `{AGAIN}` again to continue where it stopped.")

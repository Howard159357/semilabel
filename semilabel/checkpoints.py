"""Where SAM 2 checkpoints are looked for and what they are called. Standard library only, so the system
check (envcheck.py) can list them without importing PyTorch: a PyTorch that does not match the installed
NumPy prints pages of warnings on import, and the check exists to say that in one line."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_CONFIGS = {  # checkpoint file name fragment -> config shipped with the sam2 package
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
    "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
    "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
    "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
}


def guess_config(checkpoint: str) -> str:
    stem = Path(checkpoint).stem
    for key, cfg in _CONFIGS.items():
        if stem.startswith(key):
            return cfg
    raise ValueError(f"cannot tell the SAM 2 config from the file name {Path(checkpoint).name!r}; pass --config "
                     f"(one of: {', '.join(sorted(set(_CONFIGS.values())))})")


CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/{name}"
SIZES = ("tiny", "small", "base_plus", "large")


def size_rank(checkpoint: str) -> int:
    """Position of a checkpoint in SIZES (tiny first), from its file name; unknown sizes go last."""
    stem = Path(checkpoint).stem
    return next((i for i, s in enumerate(SIZES) if stem.endswith("_" + s)), len(SIZES))


CHECKPOINTS = ("sam2.1_hiera_large.pt", "sam2.1_hiera_base_plus.pt", "sam2.1_hiera_small.pt", "sam2.1_hiera_tiny.pt")


def weight_folders() -> list[Path]:
    """Where checkpoints are looked for: weights/ in the folder SemiLabel is started from, weights/ in
    the SemiLabel folder itself (so the README's place works from any folder), and $SEMILABEL_WEIGHTS."""
    out, seen = [], set()
    for folder in (Path("weights"), Path(__file__).resolve().parent.parent / "weights",
                   Path(os.environ.get("SEMILABEL_WEIGHTS", ""))):
        if str(folder) in ("", ".") or not folder.is_dir():
            continue
        key = folder.resolve()
        if key not in seen:
            seen.add(key)
            out.append(folder)
    return out


def list_checkpoints(extra: str | None = None) -> list[str]:
    """Every SAM 2 checkpoint the settings dialog can offer: the weight folders, plus ``extra``."""
    found = []
    for folder in weight_folders():
        found += sorted(str(p) for p in folder.glob("sam2*.pt") if p.is_file())
    for v in (extra, os.environ.get("SAM2_CHECKPOINT")):
        if v and Path(v).is_file() and all(Path(v).resolve() != Path(f).resolve() for f in found):
            found.insert(0, str(v))
    out, names = [], set()
    for f in found:  # one entry per file name: a fine-tuned model records only the name
        try:
            guess_config(f)
        except ValueError:
            continue
        if Path(f).name not in names:
            names.add(Path(f).name)
            out.append(f)
    return out


def find_checkpoint(explicit: str | None = None) -> str:
    """--checkpoint, else $SAM2_CHECKPOINT, else the first sam2*.pt in the weight folders.

    A path given explicitly (option or variable) must exist: a typo must not quietly load another model.
    """
    for label, value in (("--checkpoint", explicit), ("SAM2_CHECKPOINT", os.environ.get("SAM2_CHECKPOINT"))):
        if value:
            if not Path(value).is_file():
                raise FileNotFoundError(f"{label} points to {value}, which is not a file")
            return str(value)
    candidates = []
    for folder in weight_folders():
        candidates += sorted(str(p) for p in folder.glob("sam2*.pt"))
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    raise FileNotFoundError(
        "no SAM 2 checkpoint found (looked for --checkpoint, SAM2_CHECKPOINT and weights/sam2*.pt). Download one, e.g. "
        + CHECKPOINT_URL.format(name=CHECKPOINTS[0]) + " into a folder named weights, or pass --checkpoint PATH")


def paste_note(command: str, own_line: bool = True) -> str:
    """PowerShell runs a quoted path only with & in front; cmd.exe and a Linux shell take it as it is.
    On a line of its own by default, so that the command's line can be copied whole."""
    if os.name != "nt" or not command.startswith('"'):
        return ""
    return "\n           (in PowerShell, put & in front of that line)" if own_line else \
        " In PowerShell, put & in front of the quoted command."


def download_command(size: str) -> str:
    """What to type to download a checkpoint. In an environment that is not activated (install.py does not
    activate .venv) the bare command is not found, so the path of the program is given instead."""
    name = "semilabel-download"
    if shutil.which(name):
        return f"{name} {size}"
    exe = Path(sys.executable).parent / (name + (".exe" if os.name == "nt" else ""))
    if exe.is_file():
        try:
            path = str(exe.with_suffix("").relative_to(Path.cwd()))
        except ValueError:
            path = str(exe.with_suffix(""))
        # quoted only when it must be: PowerShell does not run a quoted path without & in front
        return f'"{path}" {size}' if " " in path else f"{path} {size}"
    return f"python -m semilabel.checkpoints {size}"


def default_folder() -> Path:
    """Where a downloaded checkpoint goes: weights/ next to the source when SemiLabel runs from a clone
    (pip install -e .), else weights/ in the current folder. Both are places weight_folders() looks in."""
    root = Path(__file__).resolve().parent.parent
    return (root if (root / "pyproject.toml").is_file() else Path.cwd()) / "weights"


def download(size: str, folder: Path | None = None, say=print) -> Path:
    """Fetch one SAM 2.1 checkpoint ("tiny", "small", "base_plus" or "large") into ``folder``.

    The file is written under another name and renamed only when every byte has arrived, so a download
    that was cut short never looks like a checkpoint. A complete file already there is kept.
    """
    import urllib.request
    if size not in SIZES:
        raise ValueError(f"unknown checkpoint size {size!r}; choose one of: {', '.join(SIZES)}")
    name = f"sam2.1_hiera_{size}.pt"
    folder = Path(folder) if folder else default_folder()
    target = folder / name
    url = CHECKPOINT_URL.format(name=name)
    req = urllib.request.Request(url, headers={"User-Agent": "semilabel"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except OSError as exc:  # offline: a file that is already there is used as it is
        if target.is_file():
            say(f"could not reach {url} ({exc}); using the {name} already in {folder}")
            return target
        raise
    with r:
        total = int(r.headers.get("Content-Length") or 0)
        if target.is_file() and total and target.stat().st_size == total:
            say(f"{name} is already in {folder} ({total / 2**20:.0f} MB)")
            return target
        folder.mkdir(parents=True, exist_ok=True)
        part = target.with_name(name + ".part")
        say(f"downloading {name} ({total / 2**20:.0f} MB) from {url}")
        got, shown = 0, -1
        with open(part, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                pct = int(100 * got / total) // 10 * 10 if total else -1
                if pct != shown and total:
                    shown = pct
                    say(f"  {pct:3d}%  {got / 2**20:.0f} / {total / 2**20:.0f} MB")
    if total and got != total:
        part.unlink(missing_ok=True)
        raise OSError(f"the download of {name} stopped at {got} of {total} bytes; run the command again")
    os.replace(part, target)
    say(f"saved {target}")
    return target


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Download a SAM 2.1 checkpoint into the weights folder.")
    ap.add_argument("size", nargs="?", default="tiny", choices=SIZES,
                    help="tiny (149 MB, for the CPU), small (176 MB), base_plus (309 MB) or large (856 MB, best masks)")
    ap.add_argument("--to", default=None, help="folder to put it in (default: the weights folder SemiLabel looks in)")
    a = ap.parse_args(argv)
    try:
        download(a.size, a.to)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"semilabel-download: {exc}")
    except KeyboardInterrupt:
        raise SystemExit("semilabel-download: stopped. Nothing was saved as a checkpoint; run the command again "
                         "to download it from the start.")


if __name__ == "__main__":
    main()

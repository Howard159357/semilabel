# SemiLabel

Label a few images by hand, fine-tune SAM 2 on them (under a minute on an RTX 4090, longer on a small GPU or a CPU), then label the rest with one click per object, and export the masks in the format your segmentation model reads.

It is a small local web app (Python standard-library server, plain JavaScript front end) built to answer one practical question with numbers: **how much labelling time does click-assisted annotation save compared with drawing every defect by hand?** It records the time for both, on the same images, and shows the comparison.

<p align="center"><img src="docs/images/click.gif" width="760" alt="One click on an SEM defect: SAM 2 draws the whole mask and Enter accepts it"></p>
<p align="center"><sub>One click with a fine-tuned model. SEM image: Carinthia-S dataset, CC BY 4.0.</sub></p>

**New here? Read the [illustrated guide](docs/TUTORIAL.md)**: every screen of the tool, step by step, from adding images to exporting for training.

```mermaid
flowchart LR
    A["📁 Add images"] --> B["✏️ Label 5–10 by hand"] --> C["🧠 Fine-tune SAM 2"] --> D["👆 One click per defect"] --> E["📦 Export for training"]
    classDef hand fill:#fff4e6,stroke:#f47230,color:#191919
    classDef ai fill:#e8f1fc,stroke:#257de0,color:#191919
    classDef out fill:#e6f7f2,stroke:#00b894,color:#191919
    class A,B hand
    class C,D ai
    class E out
```

## What it does

![The SemiLabel window: image list, tools, image, classes and objects](docs/images/overview.png)
<sub>The numbered areas are explained in the [guide](docs/TUTORIAL.md#1-the-screen-at-a-glance).</sub>

- **Four tools**: Click and Box (SAM 2), Polygon and Brush (manual). Hovering in Click mode previews the mask before you click; right click removes a part; `Tab` cycles the alternative masks.
- **One-click mode**: every left click becomes an accepted object.
- **Few-shot fine-tuning from the UI**: trains a copy of the SAM 2 mask decoder on the objects you have labelled. The image encoder is not touched, so a run takes from under a minute (RTX 4090) to a few minutes (small GPU) and the fine-tuned model can be switched on and off instantly.
- **Close-up pass for small objects**: SAM 2 answers at 256 × 256 for the whole image, which is coarse for a 20-pixel defect, so small objects are decoded a second time on a crop.
- **Timing built in**: active time per image and per object, clicks per object, and IoU against reference masks when you have them. Two labelling passes over the same images (*annotation sets*, e.g. `manual` and `assist`) are compared like for like.
- **Export to six formats**, several at once, with an optional train/val split. Every export includes a `README.md` that says which folder to use, how the classes are numbered and how to load the files.

## Which mask file does my model need?

| Model family | Format to export | What the label looks like |
|---|---|---|
| U-Net, DeepLab, SegFormer, MMSegmentation | **Semantic PNG** | One 8-bit PNG per image, same size, pixel value = class id, 0 = background. Never JPEG: compression changes the ids. Read the masks with Pillow: OpenCV turns the PNG's colour palette into colours. |
| Single-class U-Net, classic pipelines, SAM fine-tuning scripts | **Binary PNG per class** | One 0 / 255 PNG per image and class. |
| Instance / panoptic pipelines reading id maps | **Instance PNG** | 16-bit PNG, pixel value = object id, plus a JSON table id → class. |
| Mask R-CNN, Detectron2, MMDetection, Mask2Former, SAM / SAM 2 fine-tuning | **COCO JSON** | One `annotations.json`; each object has a polygon (or RLE), a box and a category. |
| Ultralytics YOLO-seg | **YOLO segmentation** | One `.txt` per image; each line is a class index and a normalised polygon; `data.yaml`. |
| LabelMe, X-AnyLabeling | **LabelMe JSON** | One JSON per image with polygon shapes. |

Polygon formats cannot describe holes; holes are filled in those exports. Use Semantic PNG, Instance PNG or COCO with RLE when holes matter.

The class numbers differ between formats: Semantic PNG, Binary PNG folders and COCO `category_id` use the class id (0 is background), while YOLO numbers the classes from 0 in list order. The guide written into each export has the table for your classes.

### What an export folder contains

```
exports/assist_20261216_233813/
  README.md        which folder to use, class numbers, code that loads each format
  export.json      the same information for scripts
  ATTRIBUTION.md   the data's citation and licence, copied from the project when it has one
  coco/            train/ and val/ when a validation split was asked for
  yolo_seg/        images/, labels/, data.yaml
  semantic_png/ ...
```

In the Export dialog, **I am training…** ticks the right formats for a model family (U-Net / DeepLab / SegFormer, Mask R-CNN / Detectron2 / MMDetection, YOLO-seg, SAM fine-tuning, LabelMe review). After exporting, **Show the guide** displays the README without leaving the tool.

## Install

### Quick install

You need [Python](https://www.python.org/downloads/) 3.10 to 3.14 (tried with 3.10, 3.11, 3.12 and 3.14; nothing newer), [git](https://git-scm.com/downloads) and a current Chrome, Edge or Firefox. Windows and Linux are tested; macOS has not been tried, and SAM 2 would run on the CPU only there. The install downloads from GitHub (SAM 2's repository), PyPI, pytorch.org and Meta's checkpoint server (dl.fbaipublicfiles.com), and on a Jetson from pypi.jetson-ai-lab.io; behind a filter that blocks one of them it stops at that step and says so. Then three lines:

Windows (write `py install.py` when `python` is not found):

```bat
git clone https://github.com/Howard159357/semilabel.git
cd semilabel
python install.py
```

Linux (on Debian, Ubuntu and Linux Mint, Python's venv module is a package of its own: `sudo apt install python3-venv git` first):

```bash
git clone https://github.com/Howard159357/semilabel.git
cd semilabel
python3 install.py
```

`install.py` does the rest. Everything it installs goes into this folder (pip keeps its usual download cache in your user folder):

| Step | What it does |
|---|---|
| 1 | makes a virtual environment in `.venv` |
| 2 | looks at the NVIDIA GPU and its driver, and installs the PyTorch build that fits (the CPU build when there is no NVIDIA GPU) |
| 3 | installs SemiLabel and SAM 2 |
| 4 | downloads the SAM 2.1 checkpoint that fits the computer (large with 6 GB of GPU memory or more, base_plus below that, small on a Jetson, tiny for the CPU) |
| 5 | runs the [system check](#system-check), and with a GPU the first [GPU trial](#gpu-trial) |
| 6 | makes a demo project with generated images |

What to expect, as measured on the test computers:

| Computer | Downloads | Disk space used | Time |
|---|---|---|---|
| No NVIDIA GPU, or `--cpu` | about 0.4 GB | about 1 GB (the installer asks for 3 GB free) | 4 to 7 minutes on two laptops |
| NVIDIA GPU (CUDA build of PyTorch, large checkpoint) | about 4.6 GB | about 8 GB (the installer asks for 9 GB free) | 5 to 7 minutes on a fast line, GPU trial included |
| NVIDIA Jetson (JetPack 6) | under 1 GB | about 1.5 GB (the installer asks for 3 GB free) | 6 to 8 minutes with the Python packages already in pip's cache (the first time adds their download); building SAM 2 takes 2.5 of them |

It ends with the line that starts SemiLabel. Type it in a terminal opened in the SemiLabel folder, and keep that window open while you label (Ctrl+C in it stops SemiLabel). If port 8765 is taken, SemiLabel says so; add `--port 8766`.

Windows:

```bat
.venv\Scripts\semilabel demo_project --open
```

Linux:

```bash
.venv/bin/semilabel demo_project --open
```

**The short command names.** `install.py` does not activate the environment, so in a new terminal `semilabel`, `semilabel-download` and the other commands in this README are found only with `.venv\Scripts\` (Windows) or `.venv/bin/` (Linux) in front, as above. To type them without it, activate the environment once per terminal: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux. When PowerShell answers that running scripts is disabled on this system, activate in the Command Prompt (cmd.exe) instead, or keep to the `.venv\Scripts\` form, which always works from the SemiLabel folder.

If a step fails, it stops and says which one; run `install.py` again after fixing it (finished steps are quick the second time). Stop SemiLabel before running it again. Options, written after `install.py`:

| Option | For |
|---|---|
| `--cpu` | a laptop whose graphics driver has reset or crashed before, or to keep the GPU free: installs the CPU build of PyTorch, which never touches the graphics driver, and runs everything on the CPU. An environment that already has a CUDA build keeps it: nothing runs on the GPU and labelling leaves the driver alone, but fine-tuning makes a CUDA build count the GPUs. For a driver that must not be touched, delete `.venv` first and run `install.py --cpu` without `--index` |
| `--checkpoint small` | another checkpoint (`tiny`, `small`, `base_plus`, `large`, or `none` to download nothing) |
| `--index URL` | another PyTorch build than the one chosen from the driver (the URLs are on [pytorch.org](https://pytorch.org/get-started/locally/)); with `--cpu` it only says where PyTorch is downloaded from |

More checkpoints can be added at any time with `.venv\Scripts\semilabel-download large` (`.venv/bin/semilabel-download large` on Linux; or `tiny`, `small`, `base_plus`). The page's AI settings lists them the next time it is opened; a download that is stopped leaves only a `.part` file, never a half checkpoint, and the next download of the same checkpoint replaces it.

On a Jetson the script installs the PyTorch builds for JetPack 6 (see [Linux and NVIDIA Jetson](#linux-and-nvidia-jetson)); it was tried on JetPack 6.2.1 only.

The rest of this section explains what the script chooses, and how to do the same by hand.

### Which setup fits my computer?

| Your computer | Run SAM 2 on | Checkpoint to download | Fine-tuning, 50 steps (measured) |
|---|---|---|---|
| NVIDIA GPU with 6 GB or more | the GPU | large (856 MB) | a few seconds (RTX 4090), 7 s (RTX 2080 Super, 8 GB) |
| NVIDIA GPU with about 4 GB, laptop GPUs | the GPU | small or base_plus | not timed (base_plus fits: 2.4 GB peak on a GTX 1050 Ti; that laptop's driver proved unstable, so it now runs on the CPU, last row) |
| NVIDIA Jetson (Orin Nano, 8 GB shared) | the GPU | small (176 MB) | 62 s |
| No NVIDIA GPU, an old or unstable GPU (the display driver resets) | the CPU | tiny (149 MB) | 1 min 37 s (4-core laptop), about 5 min (2-core laptop) |

Not sure? Download tiny, install as below and run `semilabel --check`. It tests this computer, runs a short GPU trial if there is a GPU, and ends with the setup to use:

```text
  Best of the downloaded checkpoints: sam2.1_hiera_small.pt on the GPU
```

When a checkpoint you have not downloaded would suit the computer clearly better, it adds a line with its link (also shown in the page's AI settings):

```text
  Better for this computer's GPU: sam2.1_hiera_large.pt (856 MB; better masks, and it fine-tunes on this GPU), not downloaded.
        -> Run: semilabel-download large
           (or download https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
           and put it in the weights folder; README, Manual install step 3).
```

Nothing has to be decided by hand: at the first start SemiLabel runs the same check and trial and picks the device and checkpoint itself (see [System check](#system-check) and [GPU trial](#gpu-trial)); AI settings changes them later.

### Manual install

You need Python 3.10 to 3.14 and git. For the SAM 2 tools an NVIDIA GPU is strongly recommended. On a CPU it works, more slowly: reading a new image takes from half a second to a few seconds (0.5 s with tiny and 2.4 s with large on the desktop CPU of the checkpoint table below; more on a laptop), a click then takes a few hundredths of a second, the hover preview is off, and so is the zoomed-in pass that sharpens small objects (`--focus` turns it back on, at about 3 s per click). Fine-tuning works on a CPU too: there it reads each training image twice (flips) plus one close-up per object, reuses images already read while labelling, and clicks wait while it reads. With tiny, 6–8 images and the default 400 steps it took 1–3 minutes on desktop CPUs, 9 minutes on a 4-core laptop and 23 minutes on a 2-core laptop (i5-7200U); 50 steps already help, and took about 5–7 minutes on that 2-core laptop (three runs: 5.2, 5.7 and 7 minutes), more than half of it reading the images. If memory is short, the Fine-tune dialog says so before it starts and offers to switch to a smaller checkpoint that fits.

A first install with a GPU downloads about 4.6 GB (PyTorch with CUDA 12.8 and its libraries about 3.75 GB, the large checkpoint 856 MB); on a 5 MB/s line that is about 15 minutes. A fresh environment is the safest start:

```bash
conda create -n semilabel python=3.11 -y
conda activate semilabel
```

**1. PyTorch 2.11 or older, and torchvision, together.** SAM 2 did not load with PyTorch 2.16, which no longer has the `torch.jit.script` it uses. SemiLabel was tried with 2.8, 2.9 and 2.11; 2.12 to 2.15 were not tried, so the install stays at 2.11 or older, and at 2.6 or newer, where loading a model file cannot run code from it. With an NVIDIA GPU, take the index URL for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install "torch>=2.6,<2.12" "torchvision<0.27" --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # want: ...+cu128 True
```

Without an NVIDIA GPU (SAM 2 then runs on the CPU):

```bash
pip install "torch>=2.6,<2.12" "torchvision<0.27" --index-url https://download.pytorch.org/whl/cpu
```

The system check builds SAM 2's image transforms, so a PyTorch that SAM 2 cannot use shows up there as a failed "SAM 2 package" line.

Install **torchvision in the same command**. SAM 2 needs it; if it is missing, step 2 fetches it from the normal package index, and pip then replaces your CUDA PyTorch with the CPU-only build without asking. A plain `pip install torch` on Windows is also the CPU-only build.

**2. SemiLabel and SAM 2.**

```bash
git clone https://github.com/Howard159357/semilabel.git
cd semilabel
pip install -e .
pip install "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
python -c "import sam2, torch; print(torch.__version__, torch.cuda.is_available())"   # still: ...+cu128 True
```

Write the SAM 2 line as above: `pip install "sam2 @ git+..."` fails, because the package inside is named `SAM-2`. If the check prints `+cpu` or `False`, repeat step 1. For the tests, `pip install -e ".[dev]"` adds pytest and PyYAML; run them with `python -m pytest -q tests`. If pytest stops at the end with `PermissionError` on a `pytest-of-...` folder in your temp folder (a leftover it cannot delete), add `--basetemp` with a folder of your own, for example `--basetemp .pytest_tmp`.

With [uv](https://docs.astral.sh/uv/) instead of conda, the same steps work with `uv venv --python 3.11` and `uv pip install ...`. On Windows the SAM 2 line can fail while uv builds it (`os error 32`, a file in uv's cache in use by another program, often a virus scanner); install it with `uv pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"` instead, which builds it against the PyTorch already installed.

**3. A SAM 2.1 checkpoint.** `semilabel-download large` (or `tiny`, `small`, `base_plus`) fetches one into the `weights` folder. Or download it yourself and put the file in a folder named `weights` inside the SemiLabel folder, or inside the folder you start SemiLabel from (or pass `--checkpoint PATH`, or set `SAM2_CHECKPOINT`; a folder named in `SEMILABEL_WEIGHTS` is searched too). The config is chosen from the file name.

| Checkpoint | Size | When |
|---|---|---|
| [sam2.1_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | 856 MB | best masks; a GPU with 6 GB or more |
| [sam2.1_hiera_base_plus.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt) | 309 MB | GPUs with about 4 GB (tried on a GTX 1050 Ti: fine-tuning peaked at 2.4 GB); suggested there by the system check |
| [sam2.1_hiera_small.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt) | 176 MB | GPUs with about 4 GB, laptops |
| [sam2.1_hiera_tiny.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | 149 MB | the CPU, or a 4 GB GPU (tried on a GTX 1050 Ti) |

GPU memory in an early run with the large checkpoint (PyTorch's own count, which leaves out the 0.5 to 0.7 GB of CUDA itself): about 1 GB once loaded, 1.3–1.8 GB while labelling and a peak of about 2.4 GB when fine-tuning during a session. The table below is a later and fuller measurement; use its numbers to judge whether a GPU is large enough.

All four sizes, measured on one RTX 4090 and its desktop CPU with the Carinthia-S demo images (480 × 480 px). GPU memory is the whole process as `nvidia-smi` reports it, CUDA included, with the feature cache full (64 images). IoU is for one click at the centre of each reference defect, on 63 images; fine-tuning used 10 other images, 400 steps. These IoU values are not comparable with the click benchmark under [Real images](#real-images-carinthia-s) or with the tutorial's table: each uses other images and another way of placing the clicks. The fine-tuning times in this README and the tutorial also come from different runs (other numbers of images and objects, images already read or not) and range from about 15 s to about 1 minute on this GPU.

| Checkpoint | Read an image, GPU / CPU | Click, GPU / CPU | GPU memory, labelling / fine-tuning peak | Fine-tuning time | IoU, stock / fine-tuned |
|---|---|---|---|---|---|
| tiny | 9 ms / 0.5 s | 28 ms / 20 ms | 2.2 / 3.0 GB | 49 s | 0.75 / 0.89 |
| small | 11 ms / 0.6 s | 42 ms / 22 ms | 2.2 / 3.0 GB | 49 s | 0.72 / 0.87 |
| base_plus | 13 ms / 1.0 s | 47 ms / 19 ms | 2.4 / 3.3 GB | 51 s | 0.78 / 0.89 |
| large | 21 ms / 2.4 s | 142 ms / 20 ms | 3.1 / 4.0 GB | 52 s | 0.75 / 0.92 |

A click is slower on the GPU than on the CPU because only the GPU adds the zoomed-in pass on small objects. CPU times depend on the CPU: an office desktop took about 2.7 s to read an image with tiny. On this one set of images (63 for the test, 10 for fine-tuning) the sizes differ little before fine-tuning; after it, large is ahead.

Without SAM 2 or a checkpoint, SemiLabel still starts, with the manual tools (polygon, brush) only; the header says why. If a path you gave with `--checkpoint` or `SAM2_CHECKPOINT` does not exist, it stops and says so. If the port is taken (another SemiLabel still running, say), it stops and suggests `--port`.

**AI settings, in the page.** The button at the left of the top bar shows what answers your clicks (for example `AI: tiny · CPU`, or `AI: off`) and opens the AI settings:

- **AI assist** on or off. Off, SAM 2 is not loaded and its memory is given back; label with Polygon and Brush.
- **SAM 2 checkpoint**: every `sam2*.pt` found in `weights` (and in `$SEMILABEL_WEIGHTS`). A fine-tuned model belongs to the checkpoint it was trained from: models of another checkpoint are greyed out in the Model menu and come back when you choose that checkpoint again. Nothing is deleted.
- **GPU or CPU**. The GPU option names the card, or says why it cannot be used (no NVIDIA driver, the CPU-only build of PyTorch, or a failed system check).
- **System check**: what was tested and what to do about anything that did not pass (see below).

A change applies at once: SAM 2 reloads in the background (a few seconds on a GPU, longer on a CPU) while Polygon and Brush keep working. The choice is stored in `project.json` and used at the next start; `--checkpoint`, `--device` and `--no-assist` on the command line take precedence. Settings cannot change during a fine-tuning run, unless it has stopped moving.

If the graphics driver stops responding (on Windows, a "display driver stopped responding and has recovered" message), the page says so and offers **Switch to the CPU**: SAM 2 is reloaded on the CPU and labelling goes on. If the page still does not respond, close SemiLabel and start it again; it starts on the CPU, as remembered. If it keeps happening, update the graphics driver. A fine-tuning run shows how many training views it has read, and warns, with the same button, when nothing has moved for a minute. So does a click or an image read that gets no answer from the GPU for 20 s.

### System check

Before SAM 2 is switched on, SemiLabel checks the computer. PyTorch, the SAM 2 package and the GPU are tried in a separate Python process with a time limit, so a broken install or a hung driver costs a message, not a frozen program. Only what passes is turned on:

| Check | If it fails |
|---|---|
| Python 3.10 or newer, PyTorch imports and computes, NumPy works with that PyTorch, SAM 2 imports | SAM 2 stays off; Polygon and Brush work |
| Checkpoint files are complete (a cut-short download is caught before it is loaded) | that file is not offered |
| The GPU runs a short test (matrix product, convolution, a memory block), within 2 minutes | the GPU is not offered; SAM 2 runs on the CPU |
| GPU memory against the checkpoint (needs measured on an RTX 4090) | a warning; under 6 GB fine-tuning uses 2 objects per step |
| Free memory against what the checkpoint needs while fine-tuning (measured: about 4 GB for tiny on the CPU, 3 GB for small on a Jetson, 2.5 GB next to a GPU of its own), and at least 4 GB in all; free disk space | a warning that names the largest smaller checkpoint that fits; it is also the one suggested |

The result is printed at start and shown in **AI settings → System check**, with what to do for each item. The mark left of the AI button sums it up (✓ all passed, ! something to look at, ✕ AI assist cannot run, – not run yet); a GPU that failed while the CPU works is a !. Click the mark to open the check; **Check again** reruns it after a fix, without a restart. While SAM 2 runs on the GPU, Check again does not open that GPU a second time (on one laptop a second process doing so hung the driver): it reports the result from when it was tested. Check again tests the GPU only when GPU is the device selected in AI settings; with the CPU selected it leaves the GPU alone. With no checkpoint chosen yet, SemiLabel starts with the largest one whose fine-tuning fits the GPU (base_plus on a 4 GB card, small on a Jetson, tiny on the CPU). The check takes about 8 s with the GPU test and about 4 s without; `--no-assist` skips it.

### GPU trial

The GPU test above is short, and a GPU can pass it and still fail in use: on one laptop (GTX 1050 Ti) it passed every time, yet the display driver reset, and three times Windows stopped with `VIDEO_TDR_FAILURE`, after the GPU had been used for a while and its memory was handed back. So the first time SAM 2 is to run on a GPU, SemiLabel first tries it the way labelling uses it, in a separate Python process, on small synthetic images:

```mermaid
flowchart TB
    subgraph T["GPU trial, in a separate Python process"]
        direction LR
        A["✅ GPU passed<br/>the system<br/>check"] --> B["① GPU run<br/>smallest<br/>downloaded<br/>checkpoint,<br/>3 images,<br/>12 clicks,<br/>20 tuning steps"] --> C["② Driver log<br/>did the display<br/>driver reset?"] --> D["③ CPU run<br/>same clicks<br/>on 2 images,<br/>timed"]
    end
    subgraph R["Result"]
        direction LR
        E{"GPU passed and<br/>2× faster<br/>than the CPU?"} -->|yes| F["⬆️ GPU step-up<br/>small,<br/>base_plus,<br/>large"] --> G["🚀 SAM 2 on<br/>the GPU<br/>largest size<br/>that passed"]
        E -->|no| P["🖥️ SAM 2 on<br/>the CPU"]
    end
    T --> R
    classDef plain fill:#eef2f6,stroke:#8c959f,color:#191919
    classDef gpu fill:#e8f1fc,stroke:#257de0,color:#191919
    classDef check fill:#fff4e6,stroke:#f47230,color:#191919
    classDef done fill:#e6f7f2,stroke:#00b894,color:#191919
    class A,D,P plain
    class B,F gpu
    class C,E check
    class G done
```

| Trial result | SAM 2 runs on |
|---|---|
| The display driver reset during the trial, or the trial hung or failed on the GPU (but works on the CPU) | the CPU, also when the GPU was chosen in AI settings before. The GPU is then not opened at start or by `--check` (not even for the short test) until the GPU or its driver changes. Choosing the GPU in AI settings asks first; `--device cuda` overrides it |
| The GPU ran out of memory with the smallest checkpoint downloaded | the CPU for now; the GPU is not closed. If other programs held much of the GPU, close them; otherwise download a smaller checkpoint. The trial runs again by itself at the next start once a smaller checkpoint is there or 1 GB more of the GPU is free |
| The GPU labels less than 2× faster than the CPU (one new image and 3 clicks) | the CPU, which is then enough; the GPU can still be chosen in AI settings |
| Otherwise | the GPU, with the largest checkpoint that passed the step-up below |

**Step-up.** On a GPU that passed, the larger checkpoints that are downloaded are then tried the same way, one size at a time and on the GPU only (2 images, 8 clicks, 20 fine-tuning steps each). The first size that fails, runs out of memory, labels an image (one read and 3 clicks) slower than 1.5 s, or would leave too little GPU memory for fine-tuning in the page (its peak in the trial × 1.25 plus 0.7 GB for CUDA itself) stops it; a display-driver reset, or a size that does not finish within 5 minutes, makes the whole trial a failure. The largest size that passed is suggested, and is the one SemiLabel starts with unless another was chosen in AI settings or with `--checkpoint`; no larger one is suggested on that GPU. A GPU that shares its memory with the CPU (a Jetson) tries no further than small. A checkpoint downloaded later, between the largest that passed and the smallest that failed, is tried at the next start, at `--check`, or when the GPU is chosen in AI settings; so is a size that ran out of memory while other programs held the GPU, once at least 1 GB more of it is free. Each size adds about 20–30 s (measured on an RTX 4090: small, base_plus and large together 75 s).

| Size tried | Stops the step-up |
|---|---|
| small, base_plus, large (only those downloaded) | an error, out of memory, slower than 1.5 s per image (one read and three clicks; the focus pass, which costs the same with every checkpoint, is timed apart), or too little room left |
| any | a display-driver reset, or not finishing within 5 minutes: SAM 2 runs on the CPU |

Without the step-up it takes half a minute to two minutes: 35 s on an RTX 4090 and 26 s on an RTX 2080 Super (the GPU labelled 17× and 10× faster than the CPU with tiny), up to two minutes on a Jetson Orin, whose CPU reads an image in about 15 s with tiny (about 20 s with small). The result is kept per computer in `~/.semilabel/gpu_trial.json` and used at every start; the trial runs again when the GPU, its driver or PyTorch changes, or when started with `--gpu-trial` (after a driver update, say). It shows as the **GPU trial** line of the system check and next to the GPU option in AI settings.

Driver resets are read from the Windows System log (`nvlddmkm` events and Display event 4101; no administrator rights needed) or, on Linux, from the kernel log (NVIDIA Xid errors), if it can be read there; nothing leaves the computer. The trial never runs while the CPU is chosen (`--device cpu`, or the CPU in AI settings), so a GPU that is not to be used is never opened. On a laptop whose display driver has reset or crashed before, start with `--device cpu` from the first start; the trial itself uses the GPU and might reset the driver once.

To check a computer without starting SemiLabel (right after installing, for example):

```bash
semilabel --check
```

It prints each item with what to do, runs the GPU trial the first time a GPU passes, and ends with the best of the downloaded checkpoints and the device (`Best of the downloaded checkpoints: ...`), plus a download link when a checkpoint not downloaded would suit the computer clearly better; the exit code is 0 when nothing failed. On a computer that is to run SAM 2 on the CPU only, `semilabel --check --device cpu` checks everything else and leaves the GPU closed.

### Linux and NVIDIA Jetson

The same steps work on Linux. Without conda, a virtual environment does it: `python3 -m venv .venv` and `. .venv/bin/activate`, then steps 1 to 3.

On an NVIDIA Jetson (JetPack 6) three things differ:

- PyTorch and torchvision come from NVIDIA's Jetson index, not pytorch.org: torch 2.8.0 and torchvision 0.23.0 from `https://pypi.jetson-ai-lab.io/jp6/cu126` worked on JetPack 6.2.1.
- Keep NumPy below 2 (`pip install "numpy<2"`); these PyTorch builds warn on import with NumPy 2.
- Install SAM 2 with `pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"`. Without that flag pip builds it against a PyTorch from the normal index, which does not run on a Jetson.

A Jetson Orin Nano shares 8 GB between the CPU and the GPU. On such a GPU SemiLabel trains on 2 objects per step instead of 8, so that fine-tuning fits. Use the tiny or small checkpoint. Large also fine-tunes, but slowly (about 4 minutes for 50 steps) and close to the memory limit (6.3 of 7.6 GB), so it can run out of memory once many images have been read. On such a GPU SemiLabel keeps the features of the last 8 images instead of 64, and hands memory back after each fine-tuning run. The server listens only on the Jetson itself; to use the page from another computer, forward the port over SSH (`ssh -L 8765:127.0.0.1:8765 user@jetson`) and open http://127.0.0.1:8765 there.

Tried so far:

| Machine | GPU | Tests | Read an image / a click (on the GPU where there is one) | Fine-tuning |
|---|---|---|---|---|
| Windows 11, desktop | RTX 4090, 24 GB | all pass | 21 ms / 142 ms (large) | 400 steps from the page: 28 s (large, GPU), 81 s (tiny, CPU) |
| Windows 10, laptop, Python 3.11 | GTX 1050 Ti, 4 GB | all pass | about 0.9 s for the first click, image read included (base_plus) | 400 steps from the page, tiny, CPU: 8.8 min. Its GPU stopped responding now and then (see below), so use the CPU there |
| Windows 10, laptop, Python 3.14, PyTorch 2.9.1 | none (i5-7200U, 2 cores) | all pass | 3.9 s / 0.19 s (tiny, CPU) | 400 steps from the page, tiny, CPU: 23.5 min |
| Linux Mint 22.3, laptop, Python 3.12 | RTX 2080 Super, 8 GB | all pass but one Windows-only test (skipped) | about 0.1 s / 0.33 s (large) | 400 steps from the page: 43 s (large, GPU), 3.1 min (tiny, CPU) |
| Jetson Orin Nano Super, JetPack 6.2.1, Python 3.10 | shared 8 GB | all pass but one Windows-only test (skipped) | 0.42 s / 0.47 s (tiny), 0.49 s / 0.55 s (small) | 400 steps from the page, small: 2.5 min |

On every one of these a model fine-tuned from the page, without the command line, was then used for clicking, also after a restart. The Jetson's CPU is too slow for SAM 2 (about 15 s to read an image with tiny, about 20 s with small); use its GPU. On the GTX 1050 Ti laptop (NVIDIA Optimus) the graphics driver stopped responding several times, during clicks and fine-tuning and, more often, while another program loaded the CUDA build of PyTorch; while SAM 2 runs on the GPU, SemiLabel's own system check therefore starts no second process. If the page says the GPU stopped responding, switch to the CPU.

## Try it on the demo data

After `install.py` the demo project is already there: skip the first line, and write the second with the `.venv` prefix that the installer printed.

```bash
semilabel-demo demo_project --n 24        # 24 synthetic SEM-like images with 4 defect classes and exact masks
semilabel demo_project --open             # http://127.0.0.1:8765
```

The demo images are generated from scratch (`semilabel/synth.py`), so they are free to publish. They imitate line/space SEM images with particles, bridges, line breaks and scratches; they are a stand-in for real inspection images, not a physical simulation. Before fine-tuning, one click on a bridge or a break tends to select the whole line; label those with **Box** (drag around the defect) and particles with **Click**, so that the model learns from good masks.

For your own data: `semilabel my_project --open` (the folder is created if it does not exist, and it can be anywhere: a full path such as `D:\labels\my_project` works too; inside the SemiLabel folder, `my_project` and `projects/` are left alone by git), then add images in any of three ways (PNG, JPEG, BMP or TIFF; 16-bit images are stretched to 8 bits for display and for the model):

- drop image files anywhere in the window;
- **+ Add images** at the bottom of the image list;
- copy them into `my_project/images/`: the list updates when you come back to the browser window.

File names keep only `A–Z a–z 0–9 _ . -`, because many training tools (OpenCV on Windows, for one) cannot open other paths; a name already in use gets `_2`, `_3`. After adding files with the button or by dropping them, a dialog lists every file that was renamed or could not be read.

## Real images: Carinthia-S

For real SEM defect images with reference masks, the tool can build a project from the public **Carinthia-S** dataset (C. Kofler and V. Hasić, Zenodo 2025, [doi:10.5281/zenodo.16895427](https://doi.org/10.5281/zenodo.16895427), CC BY 4.0). It has 4,591 images (480 × 480) of defects on unstructured wafers, each with an expert-validated binary mask and a class number 1–6. The data is not included here: download `data.zip` from the Zenodo record, unpack it, then

```bash
semilabel-carinthia path/to/carinthia-s carinthia_project --per-class 30   # the folder that holds carinthia-s.csv
semilabel carinthia_project --open
```

This picks up to 30 images per class at random (102 images with the default seed), writes the masks to `gt/` and an `ATTRIBUTION.md` with the citation and what was changed. The class list is the dataset's own: the labels 1 to 6, which the dataset does not name. Class 6 ("no visible defects") is in the list, but its images are left out because their masks are empty.

Click benchmark on that project, with the decoder fine-tuned on the reference masks of 10 images, tested on the other 92, one object per image (`semilabel-bench carinthia_project --train-from-gt 10 --whole-masks`):

| Decoder | IoU after 1 click | after 3 | after 5 | Clicks to reach IoU 0.80 | Clicks to reach IoU 0.90 |
|---|---|---|---|---|---|
| Stock SAM 2.1 (zero-shot) | 0.66 | 0.79 | 0.83 | 4.0 | 6.5 |
| Fine-tuned on 10 images | 0.78 | 0.85 | 0.88 | 3.0 | 4.5 |

By class, after one click (zero-shot → fine-tuned): class 4 0.84 → 0.93, class 3 0.74 → 0.82, class 1 0.48 → 0.65, class 2 0.49 → 0.55. In these images class 3 and class 4 are compact defects and work as one-click objects; class 1 (irregular, often fragmented marks) and class 2 (thin lines across the image) still need several clicks or a manual tool. Class 5 has 4 images and was not in the test split.

`--whole-masks` treats all pixels of the defect in an image as one object. Without it every connected fragment counts as its own object, and class 1 (30 images, 106 fragments) then dominates: in that reading the fine-tuned decoder was no better overall (IoU after one click 0.50 for both) and worse on class 1 after several clicks. Whole masks match how an annotator labels these images (one defect, one object), and the decoder was trained the same way, but the choice of reading changes the result and was made after seeing both.

## The comparison workflow

1. **Set `manual`**: label a few images with Polygon or Brush only. Press `F` (done → next) after each image.
2. **Fine-tune…**: train on the set `manual`. The new model is selected automatically.
3. **Set `assist`**: label the *same* images, and then new ones, with Click (try One-click, `Q`).
4. **Stats**: time per image and per object for both sets on the images they share, and IoU against the reference masks if the project has a `gt` folder.
5. **Export…**: pick what you are training (or tick the formats); files and a `README.md` on how to use them are written to `<project>/exports/`.

Labelling the same image twice makes the second pass easier because you already know where the defects are. For a fairer test, split the images in two halves and alternate which half is labelled by hand first; report both orders.

There is a second bias in the steps above: the model is fine-tuned on the very images it is then compared on, and a model answers more easily on images it has seen. Stats says so when it happens ("labelled with a model fine-tuned on that same image"). To avoid it, hand-label one batch for fine-tuning and run the comparison on a different batch, labelled by hand and by clicking.

### How time is measured

- **Per image**: all active time with the image open: looking, drawing, correcting, deleting. The clock pauses after 5 s without input, when the tab is hidden and while a dialog is open. The rule is the same for every tool.
- **Per object**: from the first input on the object until it is accepted.
- `Stats → Download CSV` gives one row per object for your own analysis.

One person on a handful of images is a demonstration, not a study. The tool records what happened; it does not make the sample bigger.

## What fine-tuning changes: a click benchmark

![Stock SAM 2 versus SAM 2 fine-tuned on 5 images: the same click on three unseen images](docs/images/compare.jpg)
<sub>How to read it: the left column is the image with the click (green dot) and the expert reference mask (yellow outline); the other two show the mask each model returns for that same single click (blue). IoU is how well the blue mask overlaps the reference: 1.0 is a perfect match. Same click for both models, on images the fine-tuned model never saw. More in the [guide](docs/TUTORIAL.md#6-fine-tune-sam-2-on-your-labels).</sub>

`semilabel-bench` measures the model without a human in the loop. A simulated annotator clicks the innermost point of the object, then the innermost point of the largest remaining error, up to 10 clicks. Stock and fine-tuned decoders get identical clicks.

```bash
semilabel-bench demo_project --train-from-gt 8 --steps 400
```

The benchmark loads its own copy of SAM 2. On a small GPU (4 GB) stop the SemiLabel server first, or run the benchmark with `--device cpu`; it warns when it finds a server on port 8765.

Result on the demo data (seed 0): decoder fine-tuned on the reference masks of 8 images (34 objects), tested on the other 16 images (80 objects, about 25 pixels across). SAM 2.1 Hiera-L, one RTX 4090.

| Decoder | IoU after 1 click | after 3 | after 5 | Clicks to reach IoU 0.80 | Objects reaching IoU 0.90 |
|---|---|---|---|---|---|
| Stock SAM 2.1 (zero-shot) | 0.42 | 0.64 | 0.71 | 6.0 | 15 % |
| Fine-tuned on 8 images | 0.77 | 0.83 | 0.85 | 2.6 | 42 % |

On this RTX 4090 fine-tuning took under a minute; reading a new image and a click each take well under 0.2 s (the checkpoint table above has the measured values).

What this does and does not show:

- It is one seed on synthetic images, trained from exact masks. Labels drawn by hand are less exact, and real images differ.
- "Clicks to reach" is capped at 10, so it understates how hard the difficult objects are for the stock decoder.
- The fine-tuned model still tops out near IoU 0.85 on these small objects; thin scratches are the weakest class (about 0.6 after one click). A one-pixel boundary shift on a 25-pixel object already costs about 0.1 IoU.
- It says nothing about human time. That is what the stats panel is for, and those numbers depend on the person and the images.

## Keyboard

| Key | Action | Key | Action |
|---|---|---|---|
| `C` `B` | Click / Box (SAM 2) | `P` `R` | Polygon / Brush |
| `V` | Select / pan | `Q` | One-click mode |
| `Enter` `Space` | Accept object | `Esc` | Cancel |
| `Tab` | Next candidate mask | `Ctrl+Z` `Ctrl+Y` | Undo / redo |
| `1`–`9` | Class | `Delete` | Delete selected object |
| `A` `D` | Previous / next image | `F` | Done → next image |
| Wheel, middle drag | Zoom, pan | `0` | Fit to window |
| `[` `]` | Brush size | `G` | Reference outlines |
| `L` | Hide / show the image list | `?` | Shortcut list |
| `/` | Find a class: type its name or id, `Enter` | | |

Double-click a class name to rename it; click its colour square to change the colour. The `?` dialog also switches between the dark and the light theme; the choice is kept in the browser.

**More than nine classes.** The number keys reach the first nine classes in the list. For the others press `/`, type part of the name or the id and press `Enter`; with more than nine classes the search box stays above the list. A project can have up to 255 classes (the semantic PNG stores the class id in one byte). A new class gets a colour no other class has, from a list of 25 that are easy to tell apart (each pair at least as different as the nine default colours are from one another); after that the colours repeat, so give the extra classes a colour of your own.

## Command line

```bash
semilabel PROJECT [--checkpoint PT] [--device cpu] [--port 8765] [--host 127.0.0.1] [--no-assist] [--no-focus | --focus] [--gpu-trial] [--open]
semilabel --check [--device cpu] [--gpu-trial]   # test this computer and exit; --device cpu leaves the GPU alone, --gpu-trial runs the GPU trial again
semilabel-export PROJECT --set assist --format coco yolo_seg semantic_png [--val-fraction 0.2] [--zip]
semilabel-bench PROJECT --train-from-gt 8 [--whole-masks]   # or: --model NAME --set SET
semilabel-demo PROJECT --n 24 --size 768 --seed 0
semilabel-carinthia SOURCE PROJECT [--per-class 30] [--seed 0]
```

**Security.** SemiLabel listens on this computer only (`127.0.0.1`) and answers only requests addressed to it by that name, so other web pages in the same browser cannot drive it. With `--host 0.0.0.0` (or another address) other computers can reach it: it then prints an address with a random key (`?token=...`) and answers only requests that carry that key (with `0.0.0.0` the printed address is this computer's address on its network). Anyone with the address can open and change the project, and the connection is not encrypted (no HTTPS), so use it only on a network you trust. There is no login on the local address: on a computer that several people log in to, every local account can open and change the project while SemiLabel runs. A project folder from someone else is checked when it opens (class names, colours and labels), and its fine-tuned models in `models` are loaded as weights only, so no code runs from them; still, open project folders only from people you trust. The page loads no code from elsewhere.

## Recording a demo with a scripted operator

`tools/sim_operator.mjs` drives the UI in headless Chrome and records the screen: it outlines the first images by hand with the polygon tool, fine-tunes on them, labels the same images by clicking (and `--extra N` new ones; the command below asks for none), and opens Stats. It needs Node 22+ and Chrome (ffmpeg only to join the frames into a video). On Linux, or when Chrome is installed somewhere else, add `--chrome /path/to/chrome`.

```bash
semilabel-carinthia path/to/carinthia-s sim_project
python tools/sim_targets.py sim_project targets.json --images 16 --skip-hard --balance --copy-to sim_demo
semilabel sim_demo --port 8767                         # leave running
node tools/sim_operator.mjs --url http://127.0.0.1:8767/ --targets targets.json --frames frames --train 8 --extra 0
```

`--skip-hard` leaves out images a person would also struggle with: a defect in several separate pieces (the faint side streaks of many class 1 smears) or a line under 20 px wide (all of class 2). `--balance` takes the images from each class in turn, and `--copy-to` puts the chosen images, renumbered, into a project of their own so the operator can step through them. `--exclude TEXT` drops further images by name; we used it for one class 3 image whose reference is a square around a barely visible particle. Of the 102 images in the Carinthia-S project, 28 fail these rules and one more is excluded by name; the 16 used for the recording come from classes 1, 3, 4 and 5.

The frames and their timestamps land in `frames/`; `frames.json` also holds the pacing constants and the Stats numbers of the run.

Read the result for what it is. The pointer moves along minimum-jerk paths timed by Fitts's law and every input is sent in real time, so the tool's own clock measures the session, but the pacing constants at the top of the script are assumptions, not measurements of a person. The manual pass traces the reference outline, so it never hesitates or redraws, and the first click of the assisted pass is placed with knowledge of the reference too. The recording carries a "scripted operator" badge for that reason. Three runs on Carinthia-S, 8 compared images each:

| Run | Fine-tuned on | By hand: time / image, IoU | By clicking: time / image, clicks / object, IoU |
|---|---|---|---|
| default | the 8 compared images | 16.0 s, 0.95 | 4.4 s, 1.0, 0.92 |
| `--train 8` | 8 other images | 35.8 s, 0.91 | 8.8 s, 3.5, 0.82 |
| `--train 8`, easy images only | 8 other images | 17.2 s, 0.94 | 4.9 s, 1.25, 0.93 |

The second run is the fairer one, and its compared images are harder (five of the eight are class 1 or class 2). Clicking was about four times faster there but less accurate: four of those five used all 6 clicks the script allows and ended at IoU 0.66 to 0.82, while the class 4 images reached 0.90 to 0.98 with one click. Checking the hand outlines of that run against the reference showed the other side of it: the operator skipped the faint side streaks of two class 1 images (its targets keep at most four pieces, each at least 8 % of the largest), so those two ended at IoU 0.81 and 0.89 by hand as well. The third run uses only images that are easy to label by hand; every hand outline there reached IoU 0.92 to 0.98 and every clicked one 0.89 to 0.97, with one or two clicks. It shows the tool at its best on clean, single defects, not on the hard ones.

A short demo video of SemiLabel (not in this repository) was recorded with a slower hand: while it traces a polygon, the movement and dwell times are about 2.4 times those above, which we judged closer to how people draw an outline. At that pace, on 3 images and with a decoder fine-tuned on 5 other images, tracing took 25 s per image and clicking 3.5 s, about 7 times faster. The ratio follows the assumed pace, so read these runs as a range of roughly 4 to 7 times, not as one number.

## Project folder

Everything is plain files:

```
project/
  project.json                   classes, annotation sets, and the AI settings chosen in the page
  project.json.bak               the last good copy, used if project.json cannot be read
  images/                        your images
  gt/<image>.png                 optional reference masks (pixel value = class id), used only for IoU
  ATTRIBUTION.md                 optional: where the images come from and their licence (shown in About, copied into exports)
  annotations/<set>/<image>.json objects as COCO-style RLE, with tool, time and clicks
  models/<name>/decoder.pt       fine-tuned mask decoders (about 16 MB each)
  exports/                       written by Export
  removed/                       what you removed in the page (images, sets, models): moved here, never deleted
```

Every save is written to the disk before it replaces the old file, so a crash or power failure leaves either the old or the new version. If a file still cannot be read, SemiLabel keeps it as `<name>.corrupt-<time>`, says which image it belonged to, and opens the project without it.

Removing a class is allowed only when no object uses it. An image marked done with no object is a clean example: exports include it (an all-zero mask, an empty YOLO label file, a COCO image without annotations) unless you untick that option.

## Limits

- Single user, local. The server listens on 127.0.0.1 and has no login; opening it to a network is possible but only for a network you trust (see Security under [Command line](#command-line)).
- Fine-tuning adapts the mask decoder only. If the stock encoder cannot see your objects at all, decoder fine-tuning will not fix that; encoder fine-tuning is out of scope here.
- A fine-tuned decoder belongs to the SAM 2 checkpoint it was trained from.
- Fine-tuning reads at most 60 images and 240 close-up views; beyond that it samples them. With many images the features wait in CPU memory in half precision. On the CPU, where reading is most of the time, it reads two flips of each image instead of four and one close-up per object instead of two; images already read while labelling are not read again.
- If the server stops while you work, the page keeps your changes, says how many images are not saved and sends them again when the server is back. Do not close the page while it says so.
- No video, no 3-D, no multi-user review.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q tests   # masks, storage, every exporter, stats, HTTP API; no GPU or SAM 2 needed
```

## Credits and licence

Click the SemiLabel logo in the top bar (or **?** → **About SemiLabel**) to see the version, the licence, what the tool is built on, the data terms of the open project, and the details to paste into a [bug report](https://github.com/Howard159357/semilabel/issues).

MIT (see `LICENSE`). Uses [SAM 2](https://github.com/facebookresearch/sam2) by Meta (Apache-2.0); the checkpoints, also Apache-2.0, are downloaded separately. The SEM images in the screenshots and the GIF are from the Carinthia-S dataset (C. Kofler and V. Hasić, Zenodo 2025, [doi:10.5281/zenodo.16895427](https://doi.org/10.5281/zenodo.16895427)), CC BY 4.0, shown cropped and with overlays.

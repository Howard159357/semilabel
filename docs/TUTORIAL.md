# SemiLabel: illustrated guide

Label a few images by hand, fine-tune SAM 2 on them, then label the rest with one click.
This guide walks through the whole tool, one screen at a time. For installation, see the [README](../README.md#install).

<p align="center"><img src="images/click.gif" width="760" alt="One click on a defect: SAM 2 draws the whole mask, Enter accepts it"></p>
<p align="center"><sub>Click tool with a fine-tuned model: hover to preview, click, press Enter.</sub></p>

## The idea in one picture

```mermaid
flowchart TB
    subgraph T["① Teach it, once"]
        direction LR
        A["📁 Add images"] --> B["✏️ Label 5–10 images<br/>by hand"] --> C["🧠 Fine-tune SAM 2<br/>a few minutes on a GPU"]
    end
    subgraph U["② Use it, for every other image"]
        direction LR
        D["👆 Label the rest<br/>one click per defect"] --> E["📦 Export<br/>COCO, YOLO, PNG masks"] --> F["🚀 Train your own<br/>segmentation model"]
    end
    T --> U
    classDef hand fill:#fff4e6,stroke:#f47230,color:#191919
    classDef ai fill:#e8f1fc,stroke:#257de0,color:#191919
    classDef out fill:#e6f7f2,stroke:#00b894,color:#191919
    class A,B hand
    class C,D ai
    class E,F out
```

The loop is yours to repeat: after a batch of click labels, fine-tune again on all of them and the clicks get better still.

| | By hand (Polygon, Brush) | With SemiLabel (Click) |
|---|---|---|
| What you do per defect | trace the whole outline | one click inside it |
| Clicks per defect | one per outline point, often 10–20 | 1, plus a correction now and then |
| Who decides the edge | you, point by point | SAM 2; you check it and accept |
| Needs a GPU | no | recommended; a CPU works, more slowly |
| Good for | the first 5–10 images, odd cases | everything after that |

**Contents**

1. [The screen at a glance](#1-the-screen-at-a-glance)
2. [Start a project and add images](#2-start-a-project-and-add-images)
3. [Choose a class](#3-choose-a-class)
4. [Label by hand: Polygon and Brush](#4-label-by-hand-polygon-and-brush)
5. [Label with one click: Click and Box](#5-label-with-one-click-click-and-box)
6. [Fine-tune SAM 2 on your labels](#6-fine-tune-sam-2-on-your-labels)
7. [AI settings: model size, GPU or CPU](#7-ai-settings-model-size-gpu-or-cpu)
8. [Compare labelling time](#8-compare-labelling-time)
9. [Export for training](#9-export-for-training)
10. [About, licence and help](#10-about-licence-and-help)
11. [Keyboard cheat sheet](#11-keyboard-cheat-sheet)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. The screen at a glance

![The SemiLabel window with ten numbered areas](images/overview.png)

| # | Area | What it is for |
|---|---|---|
| 1 | **Image list** | Every image in the project. The number is how many objects it has; ✓ means you marked it done. Filter by name, or tick **To do** to hide finished images. |
| 2 | **Tools** | AI tools on top (**Click**, **Box**), manual tools below (**Polygon**, **Brush**), then **Select** and **Fit**. The small letter is the shortcut. |
| 3 | **Options** | The class of the next object, **One-click** mode, brush size, mask opacity, **Reference** outlines, and **Cancel** / **Accept** for the object you are drawing. |
| 4 | **Image** | Where you label. Wheel zooms, middle-button drag pans. |
| 5 | **Classes** | Your class list. Click one or press `1`–`9`; with more than nine classes, `/` finds one by name. |
| 6 | **Objects** | Everything labelled on this image, with the time and clicks each one took. Click to select, × to delete. |
| 7 | **Set, AI, Model, Fine-tune** | Which annotation set you are labelling, the system check mark (✓ all passed, ! look at it, ✕ AI assist cannot run; click it for the details), the SAM 2 status (click it for AI settings), which model answers your clicks, and the fine-tune button. |
| 8 | **Clock** | Active time on this image. It pauses after 5 s without input. |
| 9 | **Stats, Export, ?** | Time comparison, export to training formats, and the shortcut list. |
| 10 | **Done → next** | Marks this image done and opens the next one (`F`). |

## 2. Start a project and add images

<img src="images/images.png" width="200" align="right" alt="Image list with the Add images button at the bottom">

Start the tool on a folder; it is created if it does not exist:

```bash
semilabel my_project --open
```

After `python install.py` the command lives inside the `.venv` folder: write `.venv\Scripts\semilabel` on Windows and `.venv/bin/semilabel` on Linux, as the line the installer printed does.

Then add images in any of three ways:

| Way | How | Best for |
|---|---|---|
| Drag and drop | drop files anywhere in the window | a handful of images |
| Button | **+ Add images** at the bottom of the list | picking files in a dialog |
| Folder | copy files into `my_project/images/` | hundreds of images; the list updates when you come back to the window |

PNG, JPEG, BMP and TIFF are read, 16-bit included. Names keep only `A–Z a–z 0–9 _ . -` so every training tool can open them; renamed files are listed after the upload.

<br clear="right">

Everything lives in plain files in the project folder; nothing is uploaded anywhere:

```text
my_project/
├── images/          your images
├── annotations/     one folder per annotation set, one JSON file per image
├── models/          fine-tuned decoders (about 16 MB each)
├── exports/         training data written by Export
├── gt/              optional reference masks, for IoU in Stats
└── ATTRIBUTION.md   optional: citation and licence of the images
```

If the images come from a public dataset, put its citation and licence in `ATTRIBUTION.md`. It shows in **About** and is copied into every export.

## 3. Choose a class

<img src="images/classes.png" width="220" align="right" alt="Class finder showing class 3 after typing 3">

| To… | Do this |
|---|---|
| pick the class of the next object | `1`–`9`, or click it in the list |
| pick class 10 or higher | `/`, type part of the name or id, `Enter` |
| add a class | **+** above the list |
| rename a class | double-click its name |
| change its colour | click the colour square |
| re-class an object | **Select** it (`V`), then press a number |

<br clear="right">

Class ids are the numbers your model will see: the pixel value in a semantic mask, the `category_id` in COCO. Up to 255 classes.

## 4. Label by hand: Polygon and Brush

![Polygon in progress around a defect](images/polygon.jpg)

| | **Polygon** (`P`) | **Brush** (`R`) |
|---|---|---|
| Draw | click along the outline | paint with the left button |
| Fix | right click or `Backspace` removes the last point | paint with the right button to erase |
| Finish | `Enter` or double-click closes and accepts | `Enter` accepts |
| Size | not used | `[` and `]` |
| Best for | sharp, angular edges | soft or ragged shapes |

`Ctrl+Z` / `Ctrl+Y` undo and redo. When every object on the image is labelled, press `F` (**Done → next**). An image marked done with no object counts as a clean example in the export.

## 5. Label with one click: Click and Box

![A mask drawn by SAM 2 after one click](images/click.jpg)

```mermaid
flowchart TD
    H["Hover over the defect<br/>the mask is previewed"] --> L["Left click"]
    L --> Q{"Is the mask right?"}
    Q -- "yes" --> A["Enter or Space<br/>accept"]
    Q -- "a part is missing" --> P["Left click<br/>on the missing part"]
    Q -- "too much" --> N["Right click<br/>on the extra part"]
    Q -- "wrong shape" --> T["Tab<br/>next candidate"]
    P --> Q
    N --> Q
    T --> Q
    A --> X["Next defect"]
    classDef ok fill:#e6f7f2,stroke:#00b894,color:#191919
    classDef act fill:#e8f1fc,stroke:#257de0,color:#191919
    class A,X ok
    class H,L,P,N,T act
```

| Tool | Key | Use it when |
|---|---|---|
| **Click** | `C` | most defects: one click in the middle |
| **Box** | `B` | the edge is blurry or the defect touches another structure: drag a box around it, then refine with clicks |
| **One-click** mode | `Q` | the model is reliable: every left click is accepted at once (`Ctrl+Z` undoes a bad one) |

`Esc` throws the current mask away. The hover preview needs a GPU; on a CPU you click and wait a moment.

## 6. Fine-tune SAM 2 on your labels

Out of the box SAM 2 does not know what *your* defects look like. Teach it with the images you labelled by hand.

### What is trained and what is not

```mermaid
flowchart LR
    I["🖼️ Image"] --> E["Image encoder<br/>reads the image<br/>❄️ frozen"]
    K["👆 Your clicks"] --> P["Prompt encoder<br/>❄️ frozen"]
    E --> D["Mask decoder<br/>features + clicks → mask<br/>🔥 trained on your labels"]
    P --> D
    D --> M["Mask"]
    classDef frozen fill:#eef2f6,stroke:#8c959f,color:#191919
    classDef train fill:#fff4e6,stroke:#f47230,color:#191919
    class E,P frozen
    class D train
```

| Part of SAM 2 | Job | During fine-tuning |
|---|---|---|
| Image encoder | reads the image into features (the big, slow part) | frozen: nothing changes |
| Prompt encoder | turns your clicks and boxes into numbers | frozen |
| Mask decoder | combines both into a mask (the small part) | **trained** on your labelled objects |

Because only the small decoder learns, training takes a few minutes (under a minute on an RTX 4090, longer on a small GPU or a CPU), needs only a few images, and each fine-tuned model is a 16 MB file, against 149 to 856 MB for the checkpoint. You can switch models at any time.

### How to run it

Press **Fine-tune…**, pick the annotation set to learn from and a name, then **Start**:

![Fine-tune dialog: training set, steps and model name](images/finetune.png)

![Fine-tuning finished](images/finetune_done.png)

The new model is selected in the **Model** menu at once; switch back to `zero-shot` to compare.

### What it changes

The same single click, on images the fine-tuned model never saw:

![Stock SAM 2 versus SAM 2 fine-tuned on 5 images, same click on three unseen images](images/compare.jpg)

<sub>How to read it: the left column is the image with the click (green dot) and the expert reference mask (yellow outline); the other two show the mask each model returns for that same single click (blue). IoU is how well the blue mask overlaps the reference: 1.0 is a perfect match. The rows are the first unseen test image of each defect class in the test set, not hand-picked; the decoder was fine-tuned on 5 other images.</sub>

### How many images do I need?

![Mean IoU after one and three clicks against the number of hand-labelled training images](images/curve.png)

| Images labelled by hand | IoU after 1 click | IoU after 3 clicks | Clicks to reach IoU 0.90 | Fine-tuning time |
|---|---|---|---|---|
| 0 (stock SAM 2) | 0.77 | 0.87 | 4.8 | none |
| 1 | 0.83 | 0.89 | 3.6 | 14 s |
| 2 | 0.87 | 0.92 | 2.6 | 15 s |
| 4 | 0.89 | 0.94 | 2.2 | 15 s |
| **8** | **0.90** | **0.95** | **2.0** | 16 s |
| 16 | 0.90 | 0.95 | 1.9 | 19 s |

<sub>SAM 2.1 large on an RTX 4090; 40 test images from Carinthia-S; mean of 3 random picks of training images. Your data will give other numbers.</sub>

**Rule of thumb:** label 5–10 images that cover every defect class, fine-tune, and label on. Fine-tune again later with more labels if the clicks start needing corrections.

## 7. AI settings: model size, GPU or CPU

Click the **AI** status in the top bar:

![AI settings: SAM 2 checkpoint, AI assist and GPU or CPU](images/ai.png)

| Checkpoint | Download | Pick it for |
|---|---|---|
| `sam2.1_hiera_large.pt` | 856 MB | best masks; a GPU with 6 GB or more |
| `sam2.1_hiera_base_plus.pt` | 309 MB | a GPU with about 4 GB |
| `sam2.1_hiera_small.pt` | 176 MB | a Jetson, or a 4 GB GPU that is short of memory with base_plus |
| `sam2.1_hiera_tiny.pt` | 149 MB | the CPU |

Not sure? The system check picks for you: `semilabel --check` names the best checkpoint among those you downloaded, and this dialog marks it.

- **Run on**: GPU, or CPU when there is no suitable graphics card (then a new image takes a few seconds to read, and there is no hover preview).
- **AI assist** off: SAM 2 is not loaded at all and you label with Polygon and Brush only.
- Every `sam2*.pt` file in the `weights` folder is listed. The settings are remembered per project.

## 8. Compare labelling time

To measure the time saved, label the same images twice in two **annotation sets**, for example `manual` with Polygon and `assist` with Click, the two sets every new project starts with (the screenshots in this guide come from projects whose sets are named `labels`, `hand` and `click`):

```mermaid
flowchart LR
    S1["Set 'manual'<br/>Polygon / Brush"] --> ST["📊 Stats"]
    S2["Set 'assist'<br/>Click + fine-tuned model"] --> ST
    ST --> R["Time per image and per object<br/>clicks per object<br/>IoU against reference masks"]
    ST --> CSV["Download CSV<br/>one row per object"]
```

![Stats: time per image, clicks per object and IoU for two sets](images/stats.png)

| Number | How it is measured |
|---|---|
| Time per image | active time with the image open: looking, drawing, correcting. Pauses after 5 s without input, when the tab is hidden or a dialog is open. |
| Time per object | from the first input on the object until it is accepted |
| Clicks per object | SAM 2 clicks, polygon points and brush strokes that shaped the object |
| IoU | overlap with the reference mask in `gt/`, if the project has one |

> The example above is three images labelled by a scripted operator: a demonstration of what the tool measures, not a study. For a fair test, fine-tune on one batch of images and compare on another, and alternate which set you label first.

## 9. Export for training

Press **Export…** and pick what you are training (five presets tick the formats for you), or tick the formats yourself, for example Instance PNG:

```mermaid
flowchart LR
    Q{"What are you<br/>training?"}
    Q -- "U-Net, DeepLab, SegFormer" --> S["Semantic PNG"]
    Q -- "Mask R-CNN, Detectron2, MMDetection" --> C["COCO JSON"]
    Q -- "YOLOv8-seg, YOLO11-seg" --> Y["YOLO segmentation"]
    Q -- "SAM / SAM 2" --> B["Binary PNG + COCO JSON"]
    Q -- "Instance / panoptic pipeline (tick it yourself)" --> I["Instance PNG"]
    Q -- "Review in LabelMe" --> L["LabelMe JSON"]
    classDef fmt fill:#e6f7f2,stroke:#00b894,color:#191919
    class S,C,Y,B,I,L fmt
```

![Export dialog with YOLO-seg selected](images/export.png)

What each format looks like, from one real export of the same labels:

![One labelled image exported to semantic, instance and binary PNG, the outlines that COCO and LabelMe store, and a YOLO, a COCO and a LabelMe file](images/formats.png)

| Format | Files | Class numbering |
|---|---|---|
| Semantic PNG | one 8-bit PNG per image | pixel value = class id, 0 = background |
| Instance PNG | one 16-bit PNG per image + JSON | pixel value = object id; the JSON maps objects to classes |
| Binary PNG | one folder per class, 0 / 255 masks | folder name = class id and name, for example `1_particle` |
| COCO JSON | one JSON for the whole set | `category_id` = class id |
| YOLO segmentation | one `.txt` per image + `data.yaml` | class index = position in the class list, from 0 (`names` in `data.yaml` lists them) |
| LabelMe JSON | one JSON per image, next to the image | class name as `label` |

Set a validation split if you want one. Each export folder gets a `README.md` with the folder layout, the class numbers in each format, and code that loads the files; **Show the guide** displays it right away.

## 10. About, licence and help

Click the SemiLabel logo (top left), or **?** → **About SemiLabel**:

<img src="images/about.png" width="560" alt="About dialog with version, licence, credits, data attribution and system details">

| Section | What you find |
|---|---|
| Links | **How to use** (this repository), **Report a problem** (GitHub Issues), **Source code** |
| Licence | MIT: use, change and share it, commercially too; keep the copyright notice |
| Built on | SAM 2 by Meta (Apache-2.0), PyTorch and other open-source packages |
| Data in this project | the project's `ATTRIBUTION.md` |
| For a bug report | versions, model and device: press **Copy details** and paste them into the issue |

## 11. Keyboard cheat sheet

| Key | Action | Key | Action |
|---|---|---|---|
| `C` | Click tool (SAM 2) | `P` | Polygon |
| `B` | Box tool (SAM 2) | `R` | Brush (right button erases) |
| `V` | Select / pan | `Q` | One-click mode |
| `Enter` / `Space` | Accept object | `Esc` | Cancel object |
| `Tab` | Next candidate mask | `Delete` | Delete selected object |
| `1`–`9` | Choose class | `/` | Find a class |
| `A` / `D` | Previous / next image | `F` | Done → next image |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo | `0` | Fit to window |
| `L` | Hide / show image list | `G` | Reference outlines |
| `[` / `]` | Brush size | `?` | All shortcuts, dark / light theme |

## 12. Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| The mark left of AI shows `!` or `✕` | the system check found something on this computer | click the mark: each item says what to do; **Check again** after the fix |
| Top bar says `AI: off` | AI assist is switched off | click it and switch AI assist on |
| Top bar says `AI: error` | SAM 2 or its checkpoint did not load | click it to read the reason; see the README for installing SAM 2 and the weights |
| No hover preview | SAM 2 runs on the CPU | normal on a CPU: click, then wait a moment |
| Out of GPU memory | the GPU is too small or busy | pick a smaller checkpoint, or **Switch to the CPU** in the message |
| Clicks need many corrections | the stock model does not know your defects | label 5–10 images by hand and **Fine-tune…** |
| An image is missing from the list | unsupported file, or a file that is damaged or copied only in part | check the list shown after upload; use PNG, JPEG, BMP or TIFF. A damaged file is named in a message at the bottom of the page: replace it with a good copy and it comes back |
| Fine-tuning is slow | it runs on the CPU | use fewer steps, or a machine with a GPU |

Still stuck? Open **About** → **Copy details**, and paste them into a new [issue](https://github.com/Howard159357/semilabel/issues).

---

<sub>Screenshots: SemiLabel 0.1.0. SEM images from the Carinthia-S dataset (C. Kofler and V. Hasić, Zenodo 2025, [doi:10.5281/zenodo.16895427](https://doi.org/10.5281/zenodo.16895427)), CC BY 4.0. The export example uses a synthetic image from `semilabel-demo`.</sub>

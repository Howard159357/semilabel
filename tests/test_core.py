"""Tests that need no GPU and no SAM 2: masks, storage, exporters, stats, HTTP API (manual tools only)."""
import json
import os
import time
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from semilabel import export as X
from semilabel import masks as M
from semilabel import stats
from semilabel.server import App, make_server
from semilabel.store import Project, semantic_map
from semilabel.synth import make_project
from semilabel import carinthia
from semilabel import checkpoints as C, envcheck, gputrial
from semilabel.gputrial import needed as real_trial_needed
from semilabel.envcheck import check_checkpoint as real_check_checkpoint, run_check as real_run_check


@pytest.fixture(autouse=True)
def _passing_system_check(monkeypatch):
    """The real system check starts a Python process (seconds) and opens real checkpoints; tests of other
    things get one that passes. The tests of the check itself use real_run_check and real_check_checkpoint."""
    def passing(*_a, **k):
        return {"items": [], "ai": True, "ai_reason": None, "gpu": {"ok": True, "name": "GPU"} if k.get("want_gpu") else None,
                "recommended": None, "seconds": 0.0, "checked": "now", "problems": 0}
    monkeypatch.setattr(envcheck, "run_check", passing)
    monkeypatch.setattr(envcheck, "check_checkpoint", lambda p: ("ok", Path(p).name))
    monkeypatch.setattr(gputrial, "needed", lambda *a, **k: (None, None))   # no GPU trial (a minute on a real GPU)


def disk(h, w, cy, cx, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_rle_round_trip_and_layout():
    rng = np.random.default_rng(0)
    for shape in [(7, 5), (1, 9), (40, 64)]:
        m = rng.random(shape) > 0.5
        assert np.array_equal(M.rle_decode(M.rle_encode(m)), m)
    m = np.zeros((3, 2), bool)
    m[0, 0] = True          # first pixel set -> the leading zero-run is empty
    m[2, 1] = True
    assert M.rle_encode(m) == {"size": [3, 2], "counts": [0, 1, 4, 1]}   # column-major, as COCO defines it
    assert M.rle_area(M.rle_encode(m)) == 2
    assert M.rle_encode(np.zeros((4, 4), bool))["counts"] == [16]
    with pytest.raises(ValueError):
        M.rle_decode({"size": [2, 2], "counts": [3]})


def test_polygon_round_trip_is_tight():
    m = disk(120, 160, 60, 70, 30) | disk(120, 160, 30, 130, 9)
    polys = M.mask_to_polygons(m, tolerance=0.5)
    assert len(polys) == 2
    back = np.zeros_like(m)
    for p in polys:
        back |= M.polygon_to_mask(p, *m.shape)
    assert M.iou(back, m) > 0.97
    # a mask touching the border still yields a closed polygon inside the image
    edge = np.zeros((20, 20), bool)
    edge[:5, :8] = True
    (p,) = M.mask_to_polygons(edge, tolerance=0)
    assert p.min() >= 0 and p[:, 0].max() <= 20 and abs(M.polygon_area(p) - 40) <= 2


def test_bbox_and_inner_point():
    m = np.zeros((30, 40), bool)
    m[10:20, 5:25] = True
    assert M.bbox_xywh(m) == [5, 10, 20, 10]
    x, y = M.inner_point(m)
    assert m[int(y), int(x)] and 9 <= x <= 20 and 13 <= y <= 16
    x, y = M.inner_point(m, np.random.default_rng(1))
    assert m[int(y), int(x)]


@pytest.fixture()
def project(tmp_path):
    p = make_project(tmp_path / "proj", n=3, size=128, seed=1)
    # label image 0 and 1 in "manual" with the reference objects themselves
    for name in p.image_names()[:2]:
        gt = p.load_gt(name)
        objs = [{"class_id": int(c), "tool": "polygon", "time_s": 4.0, "clicks": 6, "rle": M.rle_encode(gt == c)}
                for c in np.unique(gt) if c]
        p.save_ann("manual", name, objs, done=True, add_time_s=10.0)
    return p


def test_store_validates_and_recomputes(project):
    name = project.image_names()[0]
    ann = project.load_ann("manual", name)
    assert ann["done"] and ann["time_s"] == 10.0 and ann["objects"]
    for o in ann["objects"]:
        assert o["area"] == M.rle_area(o["rle"]) and o["bbox"] == M.bbox_xywh(M.rle_decode(o["rle"]))
    project.add_time("manual", name, 2.5)
    assert project.load_ann("manual", name)["time_s"] == 12.5
    bad = {"class_id": 1, "tool": "polygon", "rle": {"size": [5, 5], "counts": [25]}}
    with pytest.raises(ValueError):
        project.save_ann("manual", name, [bad], done=False)          # wrong mask size
    with pytest.raises(ValueError):
        project.load_ann("manual", "../project.json")                # not a listed image
    with pytest.raises(ValueError):
        project.add_set("../x")


def test_every_export_format(project, tmp_path):
    res = X.export(project, "manual", list(X.FORMATS), {"zip": True}, tmp_path / "out")
    out = tmp_path / "out"
    assert res["images"] == 2 and (tmp_path / "out.zip").exists()
    name = project.image_names()[0]
    stem = name.rsplit(".", 1)[0]
    gt = project.load_gt(name)

    sem = np.asarray(Image.open(out / "semantic_png" / "masks" / f"{stem}.png"))
    assert sem.dtype == np.uint8 and np.array_equal(sem, gt)         # exact: labels were the reference masks
    assert (out / "semantic_png" / "classes.txt").read_text().splitlines()[0] == "0 background"

    for c in project.classes:
        b = np.asarray(Image.open(out / "binary_png" / "masks" / f"{c['id']}_{c['name']}" / f"{stem}.png"))
        assert set(np.unique(b)) <= {0, 255} and np.array_equal(b > 0, gt == c["id"])

    inst = np.asarray(Image.open(out / "instance_png" / "instances" / f"{stem}.png"))
    table = json.loads((out / "instance_png" / "instances" / f"{stem}.json").read_text())
    assert inst.dtype == np.uint16 and inst.max() == len(table)

    coco = json.loads((out / "coco" / "annotations.json").read_text())
    assert len(coco["images"]) == 2 and {c["id"] for c in coco["categories"]} == {1, 2, 3, 4}
    first = [a for a in coco["annotations"] if a["image_id"] == 1]
    back = np.zeros_like(gt)
    for a in first:
        for poly in a["segmentation"]:
            back[M.polygon_to_mask(np.array(poly).reshape(-1, 2), *gt.shape)] = a["category_id"]
    assert stats.class_miou(back, gt) > 0.85                          # 128 px test images: objects are tiny
    assert (out / "coco" / "images" / name).exists()

    lines = (out / "yolo_seg" / "labels" / "train" / f"{stem}.txt").read_text().split("\n")
    vals = [float(v) for v in lines[0].split()]
    assert vals[0] == int(vals[0]) and len(vals) >= 7 and all(0 <= v <= 1 for v in vals[1:])
    import yaml
    data = yaml.safe_load((out / "yolo_seg" / "data.yaml").read_text())
    assert "path" not in data                                   # Ultralytics then uses the folder of data.yaml
    kept = json.loads((out / "export.json").read_text())
    assert kept["root"] == "." and str(out) not in json.dumps(kept)   # no full path: the export can be moved or shared
    names = data["names"]
    assert names == {i: c["name"] for i, c in enumerate(project.classes)}          # strings, in class order

    lm = json.loads((out / "labelme" / f"{stem}.json").read_text())
    assert lm["imagePath"] == name and lm["shapes"] and (out / "labelme" / name).exists()


def test_coco_rle_and_split(project, tmp_path):
    X.export(project, "manual", ["coco", "yolo_seg"], {"coco_segmentation": "rle", "val_fraction": 0.5}, tmp_path / "o")
    coco = json.loads((tmp_path / "o" / "coco" / "train" / "annotations.json").read_text())
    a = coco["annotations"][0]
    assert M.rle_area(a["segmentation"]) == a["area"]
    assert (tmp_path / "o" / "coco" / "val" / "annotations.json").exists()
    assert "val: images/val" in (tmp_path / "o" / "yolo_seg" / "data.yaml").read_text()
    with pytest.raises(ValueError):
        X.export(project, "assist", ["coco"], {}, tmp_path / "empty")  # nothing labelled in that set


def test_export_guide_matches_the_export(project, tmp_path):
    """The README written into an export names its folders, numbers the classes per format, every path in
    its code snippets exists, and none of them is a full path of this computer."""
    out = tmp_path / "g"
    res = X.export(project, "manual", ["coco", "yolo_seg", "semantic_png"], {"val_fraction": 0.5}, out)
    text = (out / "README.md").read_text(encoding="utf-8")
    assert res["guide"] == str(out / "README.md")
    for f in ("`coco/`", "`yolo_seg/`", "`semantic_png/`"):
        assert f in text
    assert "`labelme`" in text and "Not in this export" in text                  # formats left out are named
    for i, c in enumerate(project.classes):                                       # YOLO index differs from the id
        assert f"| {c['name']} | {c['id']} | {i} |" in text
    assert f"**{len(project.classes)} classes**" in text
    assert "No validation split" not in text
    import re
    paths = re.findall(r'export / "([^"]+)"', text)                              # relative to the export folder
    assert len(paths) >= 4
    for path in paths:
        assert (out / path).exists(), path
    assert (out / "yolo_seg" / "data.yaml").exists() and 'export / "yolo_seg" / "data.yaml"' in text
    assert str(out) not in text and out.as_posix() not in text and tmp_path.name not in text  # no full path: it can be shared
    X.export(project, "manual", ["yolo_seg"], {}, tmp_path / "nosplit")
    text = (tmp_path / "nosplit" / "README.md").read_text(encoding="utf-8")
    assert "No validation split" in text and "points `val` at the training images" in text


def test_stats_compare_uses_common_images(project):
    names = project.image_names()
    gt = project.load_gt(names[0])
    objs = [{"class_id": int(c), "tool": "click", "model": "zero-shot", "time_s": 1.0, "clicks": 1,
             "rle": M.rle_encode(gt == c)} for c in np.unique(gt) if c]
    project.save_ann("assist", names[0], objs, done=True, add_time_s=2.0)
    s = stats.compute(project, "manual", "assist")
    assert s["sets"]["manual"]["images"] == 2 and s["sets"]["assist"]["images"] == 1
    c = s["compare"]
    assert c["images"] == 1 and c["stats_a"]["time_s"] == 10.0 and c["stats_b"]["time_s"] == 2.0
    assert c["speedup"] == pytest.approx(5.0) and c["stats_b"]["iou"] == pytest.approx(1.0)
    assert s["sets"]["assist"]["by_tool"]["click"]["clicks_per_object"] == 1
    assert stats.objects_csv(project).splitlines()[0].startswith("set,image,object_id")


def test_stats_flags_images_the_model_was_trained_on(project):
    names = project.image_names()[:2]
    m = np.zeros(project.image_size(names[0])[::-1], bool); m[10:30, 10:30] = True
    obj = lambda tool, model: {"id": "a", "class_id": 1, "tool": tool, "model": model, "time_s": 1.0, "clicks": 1, "rle": M.rle_encode(m)}
    for n in names:
        project.save_ann("manual", n, [obj("polygon", "")], True, 10.0)
        project.save_ann("assist", n, [obj("click", "ft")], True, 2.0)
    d = project.model_dir("ft"); d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"image_names": [names[0]]}), encoding="utf-8")
    c = stats.compute(project, "manual", "assist")["compare"]
    assert (c["images"], c["seen_a"], c["seen_b"]) == (2, 0, 1)


def test_http_api_without_sam(project):
    server = make_server(App(project), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None, headers=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=headers or {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        code, raw = call("/api/project")
        info = json.loads(raw)
        assert code == 200 and info["assist"] is False and len(info["images"]) == 3
        name = info["images"][2]["name"]
        assert call("/")[0] == 200 and call("/static/app.js")[0] == 200 and call("/static/theme.js")[0] == 200
        assert call("/static/../server.py")[0] == 404
        assert json.loads(call("/api/about")[1])["version"] == info["version"]
        assert call(f"/api/image?name={name}")[1][:4] == b"\x89PNG"
        assert call("/api/image?name=..%2Fproject.json")[0] == 400

        m = np.zeros((128, 128), bool)
        m[10:30, 10:30] = True
        obj = {"id": "a", "class_id": 1, "tool": "brush", "time_s": 3.2, "clicks": 2, "rle": M.rle_encode(m)}
        code, raw = call("/api/ann", {"set": "manual", "name": name, "objects": [obj], "done": False, "add_time_s": 1.5})
        assert code == 200 and json.loads(raw)["n"] == 1
        ann = json.loads(call(f"/api/ann?set=manual&name={name}")[1])
        assert ann["objects"][0]["area"] == 400 and ann["time_s"] == 1.5
        assert np.array_equal(semantic_map(ann) == 1, m)

        assert call("/api/predict", {"name": name, "points": [[5, 5, 1]]})[0] == 400      # no SAM 2 loaded
        assert call("/api/ann", {"set": "manual", "name": name, "objects": [], "done": False},
                    {"Origin": "http://evil.example"})[0] == 403                           # other sites cannot write
        assert call("/api/project", headers={"Host": "evil.example:8765"})[0] == 403      # DNS rebinding
        assert call(f"/api/thumb?name={name}")[1][:2] == b"\xff\xd8"                      # JPEG thumbnail
        assert json.loads(call("/api/project")[1])["images"][2]["sets"]["manual"]["n"] == 1
        code, raw = call("/api/export", {"set": "manual", "formats": ["coco", "semantic_png"], "options": {}})
        assert code == 200 and json.loads(raw)["images"] == 3
        assert call(f"/api/export/guide?id={json.loads(raw)['guide_id']}")[1].startswith(b"# SemiLabel export")
        assert json.loads(call("/api/stats")[1])["sets"]["manual"]["images"] == 3

        # One connection serves many requests (the page sends one per mouse move); after an error
        # the server closes it, because the request body may still be unread.
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        for _ in range(3):
            c.request("POST", "/api/time", json.dumps({"set": "manual", "name": name, "seconds": 0.5}),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            assert r.status == 200 and r.version == 11 and not r.will_close
            r.read()
        c.request("POST", "/api/predict", "{}", {"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400 and r.will_close
        c.close()
        assert json.loads(call(f"/api/ann?set=manual&name={name}")[1])["time_s"] == 3.0
        assert call("/api/model", {"name": "no-such-model"})[0] == 400
        project.meta["model"] = "no-such-model"                     # a remembered model that is gone
        assert App(project).model == "zero-shot"
    finally:
        server.shutdown()


def test_carinthia_builder_on_a_fake_download(tmp_path):
    src = tmp_path / "data"
    (src / "images").mkdir(parents=True)
    (src / "masks").mkdir()
    lines = ["image_path;mask_path;filename;label"]
    for k, label in enumerate([1, 3, 3, 3, 4, 6, 6]):
        name = f"{k:032x}"
        Image.fromarray(np.full((48, 48), 120, np.uint8)).save(src / "images" / f"{name}.jpg")
        m = np.zeros((48, 48), np.uint8)
        if label != 6:
            m[10:20, 10:25] = 255
            m[20, 10:25] = 90            # soft edge value below the threshold
        Image.fromarray(m).save(src / "masks" / f"{name}.png")
        lines.append(f"images/{name}.jpg;masks/{name}.png;{name};{label}")
    (src / "carinthia-s.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    project, counts = carinthia.build(src, tmp_path / "proj", per_class=2, seed=0)
    assert counts == {1: 1, 3: 2, 4: 1}                      # capped per class, class 6 left out
    names = project.image_names()
    assert len(names) == 4 and [c["name"] for c in project.classes] == ["1", "2", "3", "4", "5", "6"]
    for n in names:
        label = int(n.split("_c")[1][0])
        gt = project.load_gt(n)
        assert set(np.unique(gt)) == {0, label} and (gt > 0).sum() == 150
    text = (project.root / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "10.5281/zenodo.16895427" in text and "CC BY 4.0" in text
    with pytest.raises(FileExistsError):
        carinthia.build(src, tmp_path / "proj")
    with pytest.raises(FileNotFoundError):
        carinthia.build(tmp_path / "nowhere", tmp_path / "p2")


def test_focus_window_stays_inside_and_covers_the_object():
    from semilabel.engine import focus_window
    hw = (480, 640)
    for bbox in [(300, 200, 320, 225), (0, 0, 12, 9), (630, 470, 640, 480), (100, 5, 160, 30)]:
        x0, y0, x1, y1 = focus_window(bbox, hw)
        assert x1 - x0 == y1 - y0 and (x1 - x0) % 16 == 0                       # square, snapped
        assert 0 <= x0 and 0 <= y0 and x1 <= hw[1] and y1 <= hw[0]              # inside the image
        assert x0 <= bbox[0] and y0 <= bbox[1] and x1 >= bbox[2] and y1 >= bbox[3]   # object not cut
    assert focus_window((100, 100, 300, 280), hw) is None                       # big objects need no close-up
    assert focus_window((301, 203, 318, 221), hw) == focus_window((300, 200, 320, 225), hw)   # nearby clicks share a crop


def test_scripted_operator_targets(project):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sim_targets", Path(__file__).parents[1] / "tools" / "sim_targets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.targets(project, n_images=3, tolerance=2.5, max_pieces=4)
    assert out and all(t["objects"] for t in out)
    for t in out:
        gt = project.load_gt(t["name"])
        for o in t["objects"]:
            x, y = o["inner"]
            assert gt[int(y), int(x)] == t["class_id"]                          # the click lands on the defect
            assert len(o["polygon"]) >= 3


def test_scripted_operator_skips_hard_images():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sim_targets", Path(__file__).parents[1] / "tools" / "sim_targets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    blob = np.zeros((100, 100), np.int32); blob[30:60, 30:60] = 3
    pieces = blob.copy(); pieces[80:90, 80:95] = 3
    line = np.zeros((100, 100), np.int32); line[50:53, 5:95] = 2
    assert mod.hard_reason(blob) is None
    assert "pieces" in mod.hard_reason(pieces)
    assert "thin" in mod.hard_reason(line)


# ---- fixes from the usability review -------------------------------------------------------
def test_exif_rotated_jpeg_is_shown_and_labelled_upright(tmp_path):
    p = Project(tmp_path / "exif")
    im = Image.new("RGB", (40, 20), "white")
    im.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways: the viewer turns it 90 degrees clockwise
    im.save(p.root / "images" / "phone.jpg", exif=exif.tobytes())
    from semilabel.store import load_image
    arr = load_image(p.root / "images" / "phone.jpg")
    assert arr.shape[:2] == (40, 20) and p.image_size("phone.jpg") == (20, 40)
    m = np.zeros((40, 20), bool); m[5:10, 5:10] = True
    p.save_ann("manual", "phone.jpg", [{"class_id": 1, "tool": "brush", "rle": M.rle_encode(m)}], done=True)
    assert p.load_ann("manual", "phone.jpg")["objects"][0]["area"] == 25


def test_saves_reuse_unchanged_objects_and_reject_bad_masks(project):
    name = project.image_names()[0]
    objs = project.load_ann("manual", name)["objects"]
    project.save_ann("manual", name, objs, done=True)
    again = project.load_ann("manual", name)["objects"]
    assert [(o["area"], o["bbox"]) for o in again] == [(o["area"], o["bbox"]) for o in objs]
    h, w = objs[0]["rle"]["size"]
    short = {"class_id": 1, "tool": "brush", "rle": {"size": [h, w], "counts": [h * w - 1]}}
    with pytest.raises(ValueError):
        project.save_ann("manual", name, [short], done=False)
    before = project.ann_path("manual", name).read_text(encoding="utf-8")
    project.add_time("manual", name, 1.25)  # only the clock changes
    after = json.loads(project.ann_path("manual", name).read_text(encoding="utf-8"))
    assert after["objects"] == json.loads(before)["objects"] and after["time_s"] == 11.25


def test_done_images_without_objects_are_exported_as_negatives(project, tmp_path):
    empty = project.image_names()[2]
    project.save_ann("manual", empty, [], done=True)
    r = X.export(project, "manual", ["semantic_png", "yolo_seg", "coco"], {"zip": False}, out_root=tmp_path / "ex")
    assert r["images"] == 3 and r["empty"] == 1
    root = Path(r["root"])
    stem = Path(empty).stem
    assert not np.asarray(Image.open(root / "semantic_png" / "masks" / f"{stem}.png")).any()
    assert (root / "yolo_seg" / "labels" / "train" / f"{stem}.txt").read_text().strip() == ""
    coco = json.loads(next((root / "coco").rglob("*.json")).read_text())
    assert any(i["file_name"].endswith(empty) for i in coco["images"])
    assert "negative examples" in (root / "README.md").read_text(encoding="utf-8")
    r2 = X.export(project, "manual", ["semantic_png"], {"include_empty": False}, out_root=tmp_path / "ex2")
    assert r2["images"] == 2


def test_removing_things_moves_them_aside(project):
    name = project.image_names()[0]
    project.add_set("third")
    project.remove_set("third")
    assert "third" not in project.sets
    project.set_classes(project.classes + [{"id": 99, "name": "unused", "color": "#ffffff"}])
    project.remove_class(99)
    used = project.load_ann("manual", name)["objects"][0]["class_id"]
    with pytest.raises(ValueError, match="used by"):
        project.remove_class(used)
    project.remove_image(name)
    assert name not in project.image_names()
    assert (project.root / "removed" / "images" / name).exists()
    assert (project.root / "removed" / "annotations" / "manual" / f"{Path(name).stem}.json").exists()


def test_http_remove_and_port_in_use(project):
    server = make_server(App(project), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        name = project.image_names()[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/remove",
                                     data=json.dumps({"kind": "image", "name": name}).encode())
        with urllib.request.urlopen(req) as r:
            info = json.loads(r.read())
        assert name not in [m["name"] for m in info["images"]] and info["assist_error"] is None
        with pytest.raises(OSError):
            make_server(App(project), port=port)  # a second server on the same port must fail, also on Windows
    finally:
        server.shutdown(); server.server_close()


def test_checkpoint_given_but_missing_is_an_error(tmp_path, monkeypatch):
    from semilabel.engine import find_checkpoint
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    with pytest.raises(FileNotFoundError, match="not a file"):
        find_checkpoint(str(tmp_path / "typo.pt"))
    monkeypatch.setenv("SAM2_CHECKPOINT", str(tmp_path / "gone.pt"))
    with pytest.raises(FileNotFoundError, match="SAM2_CHECKPOINT"):
        find_checkpoint(None)


def test_model_names_cannot_hide_or_overwrite(project):
    from semilabel.finetune import FinetuneConfig, FinetuneJob

    class FakeEngine:
        decoders = {"zero-shot": None, "ft-2img": None}
        checkpoint = "x.pt"

    job = FinetuneJob(FakeEngine(), project)
    for bad in ("zero-shot", "ft-2img"):
        with pytest.raises(ValueError):
            job.start("manual", bad, FinetuneConfig(steps=20))
    assert not job.running()


def test_export_writes_exif_rotated_images_upright(tmp_path):
    p = Project(tmp_path / "exif2")
    exif = Image.Exif(); exif[0x0112] = 6
    Image.new("RGB", (60, 40), "gray").save(p.root / "images" / "cam.jpg", exif=exif.tobytes())
    m = np.zeros((60, 40), bool); m[10:20, 5:15] = True
    p.save_ann("manual", "cam.jpg", [{"class_id": 1, "tool": "brush", "rle": M.rle_encode(m)}], done=True)
    r = X.export(p, "manual", ["semantic_png", "coco"], {}, out_root=tmp_path / "ex")
    root = Path(r["root"])
    img = Image.open(root / "semantic_png" / "images" / "cam.jpg")
    mask = Image.open(root / "semantic_png" / "masks" / "cam.png")
    assert img.size == mask.size == (40, 60)


def test_removing_an_image_in_use_moves_nothing(project):
    import sys
    if sys.platform != "win32":
        pytest.skip("only Windows refuses to move an open file")
    name = project.image_names()[0]
    with open(project.image_path(name), "rb"):
        with pytest.raises(OSError):
            project.remove_image(name)
    assert name in project.image_names() and project.load_ann("manual", name)["objects"]
    assert not (project.root / "removed" / "images" / name).exists()


def test_images_sharing_a_name_are_left_out(tmp_path):
    p = Project(tmp_path / "dup")
    import os
    for k, n in enumerate(["dup.png", "dup.jpg", "other.png"]):  # dup.png was there first
        Image.new("RGB", (8, 8)).save(p.root / "images" / n)
        os.utime(p.root / "images" / n, ns=(10**18 + k * 10**9, 10**18 + k * 10**9))
    assert p.image_names() == ["dup.png", "other.png"] and p.skipped_images() == ["dup.jpg"]
    with pytest.raises(ValueError):
        p.image_path("dup.jpg")


def test_gpu_failure_during_finetune_is_explained(project):
    from semilabel.finetune import FinetuneConfig, FinetuneJob

    class StuckGpu:
        decoders = {"zero-shot": None}
        checkpoint = "x.pt"
        device = "cpu"

        def embed_array(self, image):
            raise RuntimeError("CUDA error: unknown error\nCUDA kernel errors might be asynchronously reported")

        def embed(self, key, image=None, loader=None):  # the cached read, used for an image as it is
            return self.embed_array(image)

    job = FinetuneJob(StuckGpu(), project)
    job.start("manual", "ft-x", FinetuneConfig(steps=20))
    job.thread.join(10)
    st = job.status
    assert st["state"] == "error"
    assert "restart" in st["error"].lower() and "CPU" in st["error"] and st["gpu"] == "failed"
    assert st["read"] == 1 and st["to_read"] >= 1  # the view it was reading when it failed


def test_explain_error_leaves_other_messages_alone():
    from semilabel.engine import explain_error
    assert explain_error(ValueError("no such image")) == "no such image"
    assert "ran out of memory" in explain_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))


def test_ai_settings_switch_off_and_are_remembered(project):
    import time as _t
    app = App(project)
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", "Host": "127.0.0.1"})
        return json.loads(urllib.request.urlopen(req).read())

    try:
        st = call("/api/settings")
        assert st["state"] == "off" and "gpu" in st and isinstance(st["checkpoints"], list)
        call("/api/settings", {"assist": False})
        for _ in range(50):
            st = call("/api/settings")
            if st["state"] != "loading":
                break
            _t.sleep(0.05)
        assert st["state"] == "off" and st["assist"] is False
        assert Project(project.root).meta["ai"]["assist"] is False  # remembered for the next start
        info = call("/api/project")
        assert info["assist"] is False and info["ai_state"] == "off"
    finally:
        srv.shutdown()


def test_switching_ai_off_remembers_the_device_in_use(project):
    """Started with --device cpu, then AI switched off: switching it on later must offer the CPU again."""
    app = App(project)
    app.want.update(assist=True, checkpoint="/w/sam2.1_hiera_tiny.pt", device="cpu")  # as the command line set it
    app.apply_settings(False, None, None)
    for _ in range(50):
        if app.ai_state != "loading":
            break
        time.sleep(0.05)
    saved = Project(project.root).meta["ai"]
    assert saved == {"assist": False, "checkpoint": "sam2.1_hiera_tiny.pt", "device": "cpu"}
    assert app.settings()["device"] == "cpu"


def test_switching_ai_on_without_a_device_uses_the_remembered_one(project, monkeypatch, tmp_path):
    """POST {"assist": true} with no device must not pick the GPU when the CPU was remembered."""
    import semilabel.engine as E
    ck = tmp_path / "sam2.1_hiera_tiny.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(C, "list_checkpoints", lambda extra=None: [str(ck)])
    project.meta["ai"] = {"assist": False, "checkpoint": "sam2.1_hiera_tiny.pt", "device": "cpu"}
    project._save_meta()
    app = App(project)
    loaded = []
    monkeypatch.setattr(app, "load_ai", lambda c, d: loaded.append((c, d)))
    app.apply_settings(True, None, None)
    for _ in range(50):
        if loaded:
            break
        time.sleep(0.05)
    assert loaded == [(str(ck), "cpu")]
    assert Project(project.root).meta["ai"]["device"] == "cpu"


def test_switching_to_cpu_from_a_stuck_gpu_run_does_not_touch_the_gpu(project, monkeypatch, tmp_path):
    """A GPU fine-tuning run with no progress for over a minute may mean a hung driver: the switch to
    the CPU must not free GPU memory (that call would hang too) and must mark the GPU as failed."""
    import types
    torch = pytest.importorskip("torch")
    import semilabel.engine as E
    ck = tmp_path / "sam2.1_hiera_tiny.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(C, "list_checkpoints", lambda extra=None: [str(ck)])
    freed = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1))
    app = App(project)
    gpu_engine = types.SimpleNamespace(device=torch.device("cuda"), checkpoint=str(ck))
    stuck_job = types.SimpleNamespace(running=lambda: True, stop=threading.Event(),
                                      status={"state": "running", "moved": time.time() - 120})
    app.engine, app.job, app._gpu_avail = gpu_engine, stuck_job, (True, "")
    loaded = []
    monkeypatch.setattr(app, "load_ai", lambda c, d: loaded.append((c, d)))
    app.apply_settings(True, None, "cpu")
    for _ in range(50):
        if loaded:
            break
        time.sleep(0.05)
    assert loaded == [(str(ck), "cpu")]
    assert app.gpu_failed and freed == [] and app._dead == [gpu_engine] and stuck_job.stop.is_set()


def test_checkpoints_are_offered_from_small_to_large():
    from semilabel.engine import size_rank
    names = ["sam2.1_hiera_large.pt", "sam2.1_hiera_base_plus.pt", "sam2_hiera_small.pt", "sam2.1_hiera_tiny.pt", "my_sam2.pt"]
    assert sorted(names, key=lambda n: (size_rank(n), n)) == [
        "sam2.1_hiera_tiny.pt", "sam2_hiera_small.pt", "sam2.1_hiera_base_plus.pt", "sam2.1_hiera_large.pt", "my_sam2.pt"]


def test_each_checkpoint_remembers_its_own_model(project, monkeypatch):
    """tiny -> ft-a, large -> ft-b; switching back and forth selects each one again."""
    import semilabel.engine as E

    class FakeEngine:
        def __init__(self, checkpoint, config=None, device=None):
            self.checkpoint, self.device = checkpoint, type("D", (), {"type": "cpu"})()
            self.decoders = {E.ZERO_SHOT: None}
            self.lock = threading.RLock()

        def load_decoder(self, name, path):
            self.decoders[name] = None

    monkeypatch.setattr(E, "Engine", FakeEngine)
    for name, base in (("ft-a", "sam2.1_hiera_tiny.pt"), ("ft-b", "sam2.1_hiera_large.pt")):
        d = project.model_dir(name)
        d.mkdir(parents=True)
        (d / "decoder.pt").write_bytes(b"x")
        (d / "meta.json").write_text(json.dumps({"base_checkpoint": base}), encoding="utf-8")
    app = App(project)
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"

    def choose(model):
        req = urllib.request.Request(base_url + "/api/model", data=json.dumps({"name": model}).encode(),
                                     headers={"Content-Type": "application/json", "Host": "127.0.0.1"})
        urllib.request.urlopen(req).read()

    try:
        app.load_ai("/w/sam2.1_hiera_tiny.pt", "cpu")
        assert "ft-b" not in app.models()  # trained from large: not offered with tiny
        choose("ft-a")
        app.load_ai("/w/sam2.1_hiera_large.pt", "cpu")
        choose("ft-b")
        app.load_ai("/w/sam2.1_hiera_tiny.pt", "cpu")
        assert app.model == "ft-a"
        app.load_ai("/w/sam2.1_hiera_large.pt", "cpu")
        assert app.model == "ft-b"
        assert Project(project.root).meta["model_by_checkpoint"] == {"sam2.1_hiera_tiny.pt": "ft-a", "sam2.1_hiera_large.pt": "ft-b"}
        project.remove_model("ft-a")  # a removed model is forgotten everywhere
        assert "ft-a" not in Project(project.root).meta["model_by_checkpoint"].values()
    finally:
        srv.shutdown()


def test_cuda_is_hidden_only_while_a_cpu_model_is_built():
    import torch
    from semilabel.engine import _cuda_hidden
    real = torch.cuda.is_available
    with _cuda_hidden():
        assert torch.cuda.is_available() is False
    assert torch.cuda.is_available is real


def test_model_base_is_read_from_meta(project):
    d = project.model_dir("ft-a")
    d.mkdir(parents=True)
    (d / "decoder.pt").write_bytes(b"x")
    (d / "meta.json").write_text(json.dumps({"base_checkpoint": "sam2.1_hiera_tiny.pt"}), encoding="utf-8")
    assert project.model_base("ft-a") == "sam2.1_hiera_tiny.pt"
    assert project.model_base("nope") is None


def test_new_classes_get_distinct_colours(tmp_path):
    """Past the nine default colours a new class must not reuse a colour another class already has."""
    from semilabel.store import Project, PALETTE
    project = Project(tmp_path / "p")
    classes = [{"id": i, "name": f"c{i}", "color": ""} for i in range(1, 16)]
    project.set_classes(classes)
    colours = [c["color"] for c in project.classes]
    assert len(set(colours)) == 15
    project.set_classes(project.classes + [{"id": 16, "name": "new", "color": ""}])   # what the + button sends
    assert project.classes[-1]["color"] not in colours
    custom = project.classes[:2] + [{"id": 40, "name": "x", "color": ""}]
    custom[0] = dict(custom[0], color=PALETTE[2])                                  # a colour picked by hand is kept
    project.set_classes(custom)
    assert project.classes[0]["color"] == PALETTE[2] and project.classes[2]["color"] not in {PALETTE[2], project.classes[1]["color"]}
    assert len(set(PALETTE)) == len(PALETTE) >= 25
    from semilabel.store import colour_difference, MIN_COLOUR_DIFFERENCE
    closest = min(colour_difference(a, b) for i, a in enumerate(PALETTE) for b in PALETTE[i + 1:])
    assert closest >= MIN_COLOUR_DIFFERENCE                                       # no two look alike
    assert colour_difference("#53ea6c", "#73d13d") < MIN_COLOUR_DIFFERENCE        # the pair that looked alike before


def test_the_top_bar_gets_the_system_check_in_brief(project):
    app = App(project)
    assert app.info()["env"] is None   # not run yet: the mark shows a dash
    items = [{"key": "python", "status": "ok"}, {"key": "gpu", "status": "fail"}, {"key": "ram", "status": "warn"}]
    app.env = {"items": items, "ai": True, "problems": 2, "checked": "2026-12-21 10:23:34", "seconds": 3.9}
    assert app.info()["env"] == {"problems": 2, "fails": 1, "ai": True, "checked": "2026-12-21 10:23:34", "seconds": 3.9}


def test_about_shows_licence_links_and_the_data_terms(project, tmp_path):
    from semilabel import HOMEPAGE, __version__
    app = App(project)
    a = app.about()
    assert a["version"] == __version__ and a["license"] == "MIT" and a["attribution"] is None
    assert all(u.startswith(HOMEPAGE) for u in a["links"].values()) and a["system"]["python"]
    assert app.info()["homepage"] == HOMEPAGE
    (project.root / "ATTRIBUTION.md").write_text("# Data\nSome dataset, CC BY 4.0\n", encoding="utf-8")
    assert "CC BY 4.0" in app.about()["attribution"]
    # the data's terms are copied into the export and the export guide points at them
    res = X.export(project, "manual", ["semantic_png"], {}, out_root=tmp_path / "ex")
    assert "CC BY 4.0" in (tmp_path / "ex" / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "ATTRIBUTION.md" in Path(res["guide"]).read_text(encoding="utf-8")


def test_a_damaged_label_file_is_set_aside_and_the_project_still_opens(project):
    # a crash right after a save can leave a file of zeros (seen after a driver crash on Windows)
    from semilabel.store import Project
    name = project.image_names()[0]
    path = project.ann_path("manual", name)
    path.write_bytes(b"\0" * 475)
    p = Project(project.root)
    rows = {r["name"]: r for r in p.summary()}  # what /api/project lists: must not fail
    assert rows[name]["sets"]["manual"] == {"n": 0, "done": False}
    assert len(p.problems) == 1 and Path(name).stem in p.problems[0]
    kept = list(path.parent.glob(path.name + ".corrupt-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == b"\0" * 475  # kept, not deleted
    assert p.load_ann("manual", name)["objects"] == []
    p.save_ann("manual", name, [], done=True)  # and the image can be labelled again
    assert p.load_ann("manual", name)["done"] is True and len(p.problems) == 1


def test_a_damaged_project_json_falls_back_to_the_last_good_copy(project):
    from semilabel.store import Project
    project.set_classes([{"id": 1, "name": "scratch", "color": "#ff0000"}, {"id": 2, "name": "pit", "color": "#00ff00"}])
    project.meta_path.write_bytes(b"\0" * 64)
    p = Project(project.root)
    assert [c["name"] for c in p.classes] == ["scratch", "pit"]
    assert "project.json" in p.problems[0]
    assert json.loads(p.meta_path.read_text(encoding="utf-8"))["classes"] == p.classes  # rewritten from the backup
    assert list(p.root.glob("project.json.corrupt-*"))
    # with no usable backup either, the message says what to do instead of a traceback
    p.meta_path.write_text("{", encoding="utf-8")
    p.backup_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable backup"):
        Project(p.root)


def test_saves_are_flushed_to_disk_before_they_replace_the_old_file(project, monkeypatch):
    import os
    from semilabel import store
    order = []
    real = os.fsync
    monkeypatch.setattr(store.os, "fsync", lambda fd: (order.append("fsync"), real(fd))[1])
    real_replace = Path.replace
    monkeypatch.setattr(Path, "replace", lambda self, dst: (order.append("replace"), real_replace(self, dst))[1])
    project.save_ann("manual", project.image_names()[2], [], done=True)
    assert order == ["fsync", "replace"]


def test_fine_tuning_on_the_cpu_does_not_touch_a_failed_gpu(monkeypatch):
    # after a real GPU failure, torch.manual_seed reached into the broken driver and a CPU run failed at once
    torch = pytest.importorskip("torch")
    from semilabel.finetune import seed_torch

    def broken(*_a, **_k):
        raise RuntimeError("CUDA error: unknown error")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", broken)
    monkeypatch.setattr(torch.cuda, "manual_seed", broken)
    seed_torch(3, torch.device("cpu"))
    a = torch.rand(3)
    seed_torch(3, "cpu")
    assert torch.equal(a, torch.rand(3))  # still seeded: runs stay repeatable
    with pytest.raises(RuntimeError):
        seed_torch(3, "cuda")  # on the GPU it is seeded too


def test_jetson_memory_errors_count_as_out_of_memory(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from semilabel.engine import explain_error, gpu_failure
    from semilabel.finetune import default_objects_per_step
    jetson = RuntimeError('NVML_SUCCESS == r INTERNAL ASSERT FAILED at "/opt/pytorch/c10/cuda/CUDACachingAllocator.cpp":1131')
    assert gpu_failure(jetson) == "oom"  # not "failed": the GPU still works with a smaller setting
    assert "Jetson" in explain_error(jetson)
    assert gpu_failure(RuntimeError("CUDA error: unknown error")) == "failed"
    assert default_objects_per_step(torch.device("cpu")) == 8
    for integrated, want in ((True, 2), (False, 8)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d, i=integrated: SimpleNamespace(is_integrated=i))
        assert default_objects_per_step(torch.device("cuda")) == want
    for gb, want in ((4, 2), (8, 8), (24, 8)):  # a 4 GB card (GTX 1050 Ti) trains 2 objects per step too
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda _d, g=gb: SimpleNamespace(is_integrated=False, total_memory=g * 2**30))
        assert default_objects_per_step(torch.device("cuda")) == want


def test_checkpoints_in_the_semilabel_folder_are_found_from_any_folder(tmp_path, monkeypatch):
    # README: "put one file in a folder named weights inside the SemiLabel folder"
    from semilabel import checkpoints as E
    repo = tmp_path / "semilabel_repo"
    (repo / "semilabel").mkdir(parents=True)
    (repo / "weights").mkdir()
    ck = repo / "weights" / "sam2.1_hiera_tiny.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(E, "__file__", str(repo / "semilabel" / "checkpoints.py"))
    monkeypatch.delenv("SEMILABEL_WEIGHTS", raising=False)
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    elsewhere = tmp_path / "somewhere_else"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert Path(E.find_checkpoint(None)).resolve() == ck.resolve()
    assert [Path(c).name for c in E.list_checkpoints()] == ["sam2.1_hiera_tiny.pt"]
    monkeypatch.chdir(repo)  # started from the SemiLabel folder: the same folder is listed once
    assert len(E.list_checkpoints()) == 1


# ---- system check (envcheck.py) ------------------------------------------------------------
def _zip(path, nbytes=10):
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", b"x" * nbytes)
    return str(path)


def test_damaged_or_cut_short_checkpoints_are_caught(tmp_path):
    """torch.load on a half-downloaded file fails deep inside SAM 2; the check says so first."""
    bad = tmp_path / "sam2.1_hiera_large.pt"
    bad.write_bytes(b"PK\x03\x04 cut short")
    assert real_check_checkpoint(str(bad))[0] == "fail"
    short = _zip(tmp_path / "sam2.1_hiera_tiny.pt")      # a zip, but not the size of the official file
    st, detail = real_check_checkpoint(short)
    assert st == "warn" and "cut short" in detail
    assert real_check_checkpoint(_zip(tmp_path / "sam2_my_finetune.pt"))[0] == "ok"
    assert real_check_checkpoint(str(tmp_path / "missing.pt"))[0] == "fail"


def test_suggested_checkpoint_follows_gpu_memory():
    names = [f"/w/sam2.1_hiera_{s}.pt" for s in ("large", "tiny", "base_plus", "small")]
    pick = lambda gpu: Path(envcheck.recommend(names, gpu)).stem.replace("sam2.1_hiera_", "")  # noqa: E731
    assert pick({"ok": True, "total_mb": 24564}) == "large"
    assert pick({"ok": True, "total_mb": 4096}) == "base_plus"   # GTX 1050 Ti: fine-tuning large would not fit
    assert pick({"ok": True, "total_mb": 3072}) == "base_plus"   # labelling fits, fine-tuning tight everywhere
    assert pick({"ok": True, "total_mb": 7800, "integrated": True}) == "small"  # Jetson
    assert pick(None) == "tiny" and pick({"ok": False}) == "tiny"  # the CPU


def _probe_result(**over):
    ok = {"ok": True, "s": 0.1}
    rep = {"steps": {"torch": ok, "numpy": ok, "cpu": ok, "sam2": ok}, "torch": "2.6.0+cu124", "cuda_build": "12.4",
           "seconds": 1.0}
    rep.update(over)
    return rep


def test_system_check_turns_on_only_what_passed(tmp_path, monkeypatch):
    ck = [_zip(tmp_path / "sam2_my.pt")]
    gpu = {"name": "NVIDIA GeForce GTX 1050 Ti", "total_mb": 4096, "cc": "6.1", "integrated": False, "free_mb": 3900}
    run = lambda rep, want_gpu=True, cks=ck: (monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep),  # noqa: E731
                                            real_run_check(tmp_path, want_gpu=want_gpu, checkpoints=cks))[1]
    r = run(_probe_result(gpu_present=True, gpu=gpu, steps=dict(_probe_result()["steps"], gpu={"ok": True, "s": 0.4})))
    assert r["ai"] and r["gpu"]["ok"] and r["gpu"]["name"].endswith("1050 Ti")
    # a PyTorch built without kernels for this GPU: AI on, the GPU not offered, and why
    r = run(_probe_result(gpu_present=True, gpu=gpu, steps=dict(_probe_result()["steps"], gpu={
        "ok": False, "error": "RuntimeError: CUDA error: no kernel image is available for execution on the device"})))
    assert r["ai"] and not r["gpu"]["ok"] and "does not support" in r["gpu"]["reason"]
    # a driver that hangs: the child is stopped, the GPU marked as not usable
    r = run(_probe_result(gpu_present=True, gpu=gpu, stuck_at="gpu", error="the gpu test did not finish within 120 s"))
    assert r["ai"] and not r["gpu"]["ok"] and "did not finish" in r["gpu"]["reason"]
    # no NVIDIA GPU: not a failure, the CPU is used
    r = run(_probe_result(gpu_present=False))
    assert r["ai"] and not r["gpu"]["ok"] and not any(i["status"] == "fail" for i in r["items"])
    # PyTorch missing, NumPy mismatch, SAM 2 missing, or no checkpoint: AI stays off, with the reason
    r = run({"steps": {"torch": {"ok": False, "error": "ModuleNotFoundError: No module named 'torch'"}}, "seconds": 0.1})
    assert not r["ai"] and "PyTorch" in r["ai_reason"]
    r = run(_probe_result(steps=dict(_probe_result()["steps"], numpy={"ok": False, "error": "RuntimeError: Numpy is not available"})))
    assert not r["ai"] and "NumPy" in r["ai_reason"]
    r = run(_probe_result(steps=dict(_probe_result()["steps"], sam2={"ok": False, "error": "ModuleNotFoundError: No module named 'sam2'"})))
    assert not r["ai"] and "SAM 2" in r["ai_reason"]
    r = run(_probe_result(), cks=[])
    assert not r["ai"] and "checkpoint" in r["ai_reason"]
    # the CPU was chosen: the GPU is not touched at all
    r = run(_probe_result(), want_gpu=False)
    assert r["ai"] and r["gpu"] is None


def test_a_hung_test_process_is_stopped(monkeypatch):
    """A GPU driver that hangs must cost the time limit, not the server."""
    monkeypatch.setattr(envcheck, "_PROBE", 'import time\nprint("SEMILABEL_STEP gpu", flush=True)\ntime.sleep(60)\n')
    t = time.time()
    rep = envcheck.probe(True, timeout=3)
    assert time.time() - t < 30
    assert rep["stuck_at"] == "gpu" and "did not finish" in rep["error"]


def test_the_test_process_really_runs_pytorch():
    pytest.importorskip("torch")
    rep = envcheck.probe(False)
    assert rep["steps"]["torch"]["ok"] and rep["steps"]["cpu"]["ok"] and rep["steps"]["numpy"]["ok"], rep
    assert "gpu" not in rep["steps"]  # the CPU only: the GPU is not touched


def test_ai_is_switched_on_only_after_the_check_passes(project, monkeypatch, tmp_path):
    import semilabel.engine as E
    ck = tmp_path / "sam2.1_hiera_tiny.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(C, "list_checkpoints", lambda extra=None: [str(ck)])
    app = App(project)
    app._gpu_avail = (True, "")
    loaded = []
    monkeypatch.setattr(app, "load_ai", lambda c, d: loaded.append((c, d)))
    failing = {"items": [], "ai": False, "ai_reason": "system check: SAM 2 package: not installed", "gpu": None,
               "recommended": None, "seconds": 0.0, "checked": "now", "problems": 1}
    monkeypatch.setattr(envcheck, "run_check", lambda *a, **k: failing)
    with pytest.raises(ValueError, match="cannot be switched on"):
        app.apply_settings(True, None, "cpu")
    assert app.ai_state == "off" and loaded == []
    # the GPU, not tested yet, fails its test: the GPU is refused and then no longer offered
    gpu_bad = dict(failing, ai=True, ai_reason=None, gpu={"ok": False, "reason": "the GPU test on GPU failed: boom"})
    monkeypatch.setattr(envcheck, "run_check", lambda *a, **k: gpu_bad)
    with pytest.raises(ValueError, match="GPU is not used"):
        app.apply_settings(True, None, "cuda")
    assert app.gpu_info()["available"] is False and "boom" in app.gpu_info()["reason"]
    with pytest.raises(ValueError, match="GPU cannot be used"):
        app.apply_settings(True, None, "cuda")
    app.apply_settings(True, None, "cpu")  # the CPU still works
    for _ in range(50):
        if loaded:
            break
        time.sleep(0.05)
    assert loaded == [(str(ck), "cpu")]


def test_check_command_exit_code(monkeypatch, capsys):
    from semilabel.server import main
    item = {"key": "gpu", "label": "GPU", "status": "fail", "detail": "the GPU test failed", "fix": "Update the driver."}
    rep = {"items": [item], "ai": True, "ai_reason": None, "gpu": {"ok": False}, "recommended": "sam2.1_hiera_tiny.pt",
           "seconds": 1.0, "checked": "now", "problems": 1}
    monkeypatch.setattr(envcheck, "run_check", lambda *a, **k: rep)
    with pytest.raises(SystemExit) as ex:
        main(["--check"])
    out = capsys.readouterr().out
    assert ex.value.code == 1 and "FAIL  GPU" in out and "Update the driver." in out and "runs on the CPU" in out
    rep["items"] = [dict(item, status="ok")]
    with pytest.raises(SystemExit) as ex:
        main(["--check"])
    assert ex.value.code == 0


def test_the_check_does_not_import_pytorch_itself():
    """A PyTorch built for another NumPy prints pages of warnings on import; the check must only report it."""
    import subprocess
    import sys
    code = ("import sys; from semilabel import envcheck, server; from semilabel.checkpoints import list_checkpoints; "
            "list_checkpoints(); print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(__file__).parent.parent))
    assert out.stdout.strip() == "False", out.stderr


def test_check_advice_is_consistent(tmp_path, monkeypatch):
    """Under 6 GB the check says what fine-tuning does (2 objects per step), by the same rule fine-tuning uses."""
    ck = [_zip(tmp_path / "sam2.1_hiera_base_plus.pt")]
    gpu = {"name": "NVIDIA GeForce GTX 1050 Ti", "total_mb": 4096, "cc": "6.1", "integrated": False, "free_mb": 3900}
    rep = _probe_result(gpu_present=True, gpu=gpu, steps=dict(_probe_result()["steps"], gpu={"ok": True, "s": 0.4}))
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep)
    monkeypatch.setattr(envcheck, "memory_gb", lambda: (7.4, 4.2))
    r = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck)
    mem = next(i for i in r["items"] if i["key"] == "gpumem")
    assert mem["status"] == "ok" and "2 objects per step" in mem["detail"]
    assert envcheck.objects_per_step(4096, False) == 2 and envcheck.objects_per_step(8192, False) == 8
    assert envcheck.objects_per_step(7600, True) == 2
    ram = next(i for i in r["items"] if i["key"] == "ram")
    assert ram["status"] == "ok" and ram["detail"].startswith("7.4 GB") and "enough for base_plus" in ram["detail"]
    disk = next(i for i in r["items"] if i["key"] == "disk")
    assert " on ." not in disk["detail"]
    assert "\n        -> " in "\n".join(envcheck.report_lines(dict(r, items=[dict(ram, status="warn", fix="Close it.")]), fixes=True))


def _ram(tmp_path, monkeypatch, size, total, free, gpu=None, own=0.0):
    ck = [_zip(tmp_path / f"sam2.1_hiera_{size}.pt")]
    over = dict(gpu_present=True, gpu=gpu, steps=dict(_probe_result()["steps"], gpu={"ok": True, "s": 0.2})) if gpu else {}
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result(**over))
    monkeypatch.setattr(envcheck, "memory_gb", lambda: (total, free))
    r = real_run_check(tmp_path, want_gpu=bool(gpu), checkpoint=ck[0], checkpoints=ck, own_gb=own)
    return next(i for i in r["items"] if i["key"] == "ram")


def test_memory_is_judged_by_what_the_checkpoint_needs(tmp_path, monkeypatch):
    """Not a share of the total, not a fixed 8 GB: an 8 GB Jetson reports 7.4 GB and runs small well."""
    jetson = {"name": "Orin", "total_mb": 7600, "cc": "8.7", "integrated": True, "free_mb": 4000}
    assert _ram(tmp_path, monkeypatch, "small", 7.4, 4.2, jetson)["status"] == "ok"
    big = _ram(tmp_path, monkeypatch, "large", 7.4, 4.2, jetson)   # large peaked at 6.3 GB there
    assert big["status"] == "warn" and "large needs about 6.3 GB" in big["detail"] and "smaller checkpoint" in big["fix"]
    assert _ram(tmp_path, monkeypatch, "tiny", 64.0, 2.0)["status"] == "warn"            # a busy computer, on the CPU
    assert _ram(tmp_path, monkeypatch, "tiny", 64.0, 9.0)["status"] == "ok"             # 14 % free is plenty here
    assert _ram(tmp_path, monkeypatch, "tiny", 64.0, 2.0, own=3.0)["status"] == "ok"    # what SemiLabel holds counts
    small = _ram(tmp_path, monkeypatch, "tiny", 3.5, 3.0)
    assert small["status"] == "warn" and "less than 4 GB" in small["fix"]


def test_short_memory_names_the_smaller_checkpoint_that_fits(tmp_path, monkeypatch):
    """Not just "choose a smaller checkpoint": which one, and what it needs; the default pick follows."""
    cks = [_zip(tmp_path / f"sam2.1_hiera_{s}.pt") for s in ("tiny", "small", "base_plus", "large")]
    jetson = {"ok": True, "name": "Orin", "total_mb": 7600, "cc": "8.7", "integrated": True, "free_mb": 4000}
    adv = envcheck.memory_advice(cks[3], cks, "shared", 4.2)
    assert adv["suggest"] == "sam2.1_hiera_small.pt" and adv["need"] == 6.3
    assert "Choose small in AI settings (about 3.0 GB" in envcheck.memory_fix(adv)
    assert envcheck.memory_advice(cks[1], cks, "shared", 4.2) is None
    low = envcheck.memory_advice(cks[0], cks, "cpu", 1.0)   # a CPU-only laptop with a job running
    assert low["suggest"] is None and low["smallest"] and "tiny is the smallest" in envcheck.memory_fix(low)
    assert envcheck.recommend(cks, jetson, 4.2).endswith("small.pt")
    assert envcheck.recommend(cks, jetson, 3.2).endswith("small.pt")   # nothing fits: the usual pick stays
    big = {"ok": True, "total_mb": 24564, "integrated": False}
    assert envcheck.recommend(cks, big, 20.0).endswith("large.pt") and envcheck.recommend(cks, big, None).endswith("large.pt")
    item = _ram(tmp_path, monkeypatch, "large", 7.4, 4.2, dict(jetson, free_mb=4000))
    assert item["status"] == "warn" and "Choose" not in item["fix"]   # only large in that folder: nothing to name


def test_fine_tune_dialog_hears_about_short_memory(project, monkeypatch, tmp_path):
    cks = [_zip(tmp_path / f"sam2.1_hiera_{s}.pt") for s in ("tiny", "base_plus")]
    monkeypatch.setattr(C, "list_checkpoints", lambda extra=None: cks)
    app = App(project)
    app.engine = type("E", (), {"checkpoint": cks[1], "device": type("D", (), {"type": "cpu"})()})()
    monkeypatch.setattr(envcheck, "memory_gb", lambda: (16.0, 2.5))
    monkeypatch.setattr(envcheck, "process_memory_gb", lambda: 2.0)   # 4.5 GB: tiny fits, base_plus not
    m = app.finetune_memory()
    assert m["suggest"] == "sam2.1_hiera_tiny.pt" and m["device"] == "cpu" and m["have"] == 4.5 and "Choose tiny" in m["fix"]
    assert app.settings()["suggested"]["cpu"] == "sam2.1_hiera_tiny.pt"
    monkeypatch.setattr(envcheck, "memory_gb", lambda: (16.0, 9.0))
    assert app.finetune_memory() is None


def test_a_hidden_gpu_is_not_blamed_on_the_driver(tmp_path, monkeypatch):
    """CUDA_VISIBLE_DEVICES="" on Windows: available, but no device. Not "update the NVIDIA driver"."""
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    rep = _probe_result(gpu_present=False, cuda_available=True, cuda_visible="")
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep)
    r = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck)
    g = next(i for i in r["items"] if i["key"] == "gpu")
    assert g["status"] == "off" and "CUDA_VISIBLE_DEVICES" in g["detail"] and "driver" not in g["fix"]
    assert r["ai"] and r["fails"] == 0 and r["gpu"]["ok"] is False


def test_a_gpu_in_use_is_not_opened_again_by_the_check(tmp_path, monkeypatch):
    """Check again while SAM 2 runs on the GPU: the child process does not touch the GPU (it broke a laptop's driver)."""
    ck = [_zip(tmp_path / "sam2.1_hiera_base_plus.pt")]
    asked = []
    monkeypatch.setattr(envcheck, "probe", lambda want_gpu, timeout=None: asked.append(want_gpu) or _probe_result())
    known = {"ok": True, "name": "NVIDIA GeForce GTX 1050 Ti", "total_mb": 4096, "cc": "6.1", "free_mb": 900, "tested_at": "11:47:33"}
    r = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck, gpu_known=known)
    assert asked == [False]
    g = next(i for i in r["items"] if i["key"] == "gpu")
    assert g["status"] == "ok" and "not tested again" in g["detail"] and "11:47:33" in g["detail"]
    assert r["gpu"]["ok"] and not any(i["key"] == "gpufree" for i in r["items"])   # its memory is SAM 2's own now


def test_a_gpu_in_use_gets_no_child_process_at_all(tmp_path, monkeypatch):
    """On the GTX 1050 Ti laptop a child that only imported the CUDA build of PyTorch broke the driver."""
    ck = [_zip(tmp_path / "sam2.1_hiera_base_plus.pt")]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    first = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck)
    assert first["probe"]["torch"] == "2.6.0+cu124"
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: pytest.fail("a child process was started"))
    known = {"ok": True, "name": "GTX 1050 Ti", "total_mb": 4096, "cc": "6.1", "tested_at": "14:14:13"}
    r = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck, gpu_known=known, previous=first)
    assert r["ai"] and next(i for i in r["items"] if i["key"] == "sam2")["detail"] == "installed (result of the last check)"
    bad = dict(first, probe=dict(first["probe"], error="the torch test did not finish"))
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    assert real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck, gpu_known=known, previous=bad)["ai"]


def test_a_refresh_after_a_switch_keeps_what_the_gpu_did(tmp_path, monkeypatch):
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    rep = _probe_result(gpu_present=True, gpu={"name": "RTX", "total_mb": 8192, "cc": "7.5", "integrated": False, "free_mb": 8000},
                        steps=dict(_probe_result()["steps"], gpu={"ok": False, "error": "RuntimeError: CUDA error: no kernel image is available"}))
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep)
    first = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck)
    assert first["fails"] == 1 and first["ai"]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: pytest.fail("a refresh starts no child process"))
    r = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck, previous=first, reuse_probe=True)
    assert r["fails"] == 1 and next(i for i in r["items"] if i["key"] == "gpu")["status"] == "fail"   # still a !
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    fresh = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck, previous=first)  # Check again
    assert next(i for i in fresh["items"] if i["key"] == "gpu")["status"] == "fail"   # on the CPU: kept, not tested
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    none = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck)   # never tested: says so
    assert next(i for i in none["items"] if i["key"] == "gpu")["status"] == "off"


def test_a_pytorch_too_new_for_sam2_fails_the_check(tmp_path, monkeypatch):
    """PyTorch 2.16 dropped torch.jit.script: SAM 2 imports, but its predictor cannot be built."""
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    rep = _probe_result(torch="2.16.0+cpu", cuda_build=None,
                        steps=dict(_probe_result()["steps"], sam2={"ok": False, "error": "AttributeError: module 'torch.jit' has no attribute 'script'"}))
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep)
    r = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck)
    s = next(i for i in r["items"] if i["key"] == "sam2")
    assert not r["ai"] and s["status"] == "fail" and "2.16.0" in s["detail"] and "2.11 or older" in s["fix"]
    assert "SAM2Transforms" in envcheck._PROBE   # the child builds what the predictor builds


def test_a_gpu_hidden_on_linux_is_not_blamed_on_the_driver(tmp_path, monkeypatch):
    """On Linux torch reports no CUDA at all when CUDA_VISIBLE_DEVICES is empty."""
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result(gpu_present=False, cuda_available=False, cuda_visible=""))
    g = next(i for i in real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck)["items"] if i["key"] == "gpu")
    assert "CUDA_VISIBLE_DEVICES" in g["detail"] and "driver" not in g["fix"]


def test_the_memory_line_names_what_semilabel_holds(tmp_path, monkeypatch):
    item = _ram(tmp_path, monkeypatch, "small", 7.4, 1.9, {"name": "Orin", "total_mb": 7600, "cc": "8.7", "integrated": True, "free_mb": 2000}, own=2.4)
    assert item["status"] == "ok" and item["detail"].startswith("7.4 GB, 1.9 GB free + 2.4 GB held by SemiLabel")


def test_memory_is_handed_back_after_fine_tuning_on_the_cpu():
    from semilabel.finetune import release_gpu_cache
    release_gpu_cache(type("E", (), {"device": type("D", (), {"type": "cpu"})()})())   # no GPU call, no error


def test_check_again_keeps_off_a_gpu_in_use(project, monkeypatch):
    app = App(project)
    seen = {}
    monkeypatch.setattr(envcheck, "run_check", lambda *a, **k: seen.update(k) or {"gpu": None, "items": [], "ai": True})
    app.engine = type("E", (), {"device": type("D", (), {"type": "cuda"})()})()
    app.gpu_check = known = {"ok": True, "name": "GPU"}
    app.run_check(want_gpu=True)
    assert seen["gpu_known"] == known and seen["own_gb"] >= 0
    app.gpu_failed = True   # a failed GPU is not "in use": nothing is reused (and nothing tests it either)
    app.run_check(want_gpu=False)
    assert seen["gpu_known"] is None


def test_after_a_gpu_failure_the_check_says_so(project, monkeypatch):
    app = App(project)
    passed = {"key": "gpu", "label": "GPU", "status": "ok", "detail": "test passed in 0.3 s", "fix": ""}
    monkeypatch.setattr(envcheck, "run_check", lambda *a, **k: {"gpu": {"ok": True}, "items": [dict(passed)], "ai": True,
                                                                  "fails": 0, "problems": 0})
    app.gpu_failed = True
    rep = app.run_check(want_gpu=False, refresh=True)
    assert rep["items"][0]["status"] == "fail" and "stopped responding" in rep["items"][0]["detail"]
    assert rep["fails"] == 1 and rep["problems"] == 1 and rep["ai"]   # a "!", labelling with SAM 2 goes on


def test_a_gpu_call_that_never_returns_lets_the_cpu_take_over(project, monkeypatch):
    import semilabel.server as SV
    app = App(project)
    app.engine = type("E", (), {"device": type("D", (), {"type": "cuda"})()})()
    with app.gpu_call():
        assert app.gpu_stalled_s() < 1
        app._gpu_calls = {k: v - 100 for k, v in app._gpu_calls.items()}   # as if it started 100 s ago
        assert app.gpu_stalled_s() > SV.GPU_STALL_S
        with pytest.raises(ValueError):   # no checkpoint here; the stuck GPU is marked before that
            app.apply_settings(True, "nothing.pt", "cpu")
        assert app.gpu_failed
    assert app.gpu_stalled_s() == 0


def test_a_broken_pytorch_is_not_imported_again_by_the_server(project):
    app = App(project)
    app.env = {"items": [{"key": "numpy", "label": "NumPy", "status": "fail"}], "ai": False}
    g = app.gpu_info()
    assert g["available"] is False and "NumPy" in g["reason"]


def test_fine_tuning_on_the_cpu_reads_fewer_views_and_reuses_the_cache(tmp_path):
    import numpy as np
    from semilabel.finetune import FinetuneConfig, cpu_config, finetune
    cfg = cpu_config(FinetuneConfig(steps=20))
    assert (cfg.flip_views, cfg.crops_per_object) == (2, 1)

    class Counting:
        decoders = {"zero-shot": None}
        device = "cpu"

        def __init__(self):
            self.reads, self.cached = 0, []

        def embed_array(self, image):
            self.reads += 1
            raise InterruptedError("enough")   # stop before training: only the reading is counted here

        def embed(self, key, image=None, loader=None):
            self.cached.append(key)
            return {"image_embed": None, "high_res_feats": []}, image.shape[:2]

    eng = Counting()
    img, m = np.zeros((32, 32, 3), np.uint8), np.zeros((32, 32), bool)
    m[8:16, 8:16] = True
    with pytest.raises(InterruptedError):
        finetune(eng, [(img, [m]), (img, [np.zeros_like(m)])], cfg, keys=["a:1", "b:1"])
    assert eng.cached == ["a:1"] and eng.reads == 1   # the image as it is came from the cache; b had no objects


def test_ai_settings_suggest_a_checkpoint_per_device(project, monkeypatch):
    import semilabel.engine as E
    names = [f"/w/sam2.1_hiera_{s}.pt" for s in ("tiny", "small", "base_plus", "large")]
    monkeypatch.setattr(C, "list_checkpoints", lambda extra=None: names)
    monkeypatch.setattr(Path, "stat", lambda self, **k: type("St", (), {"st_size": 2**20, "st_mode": 0o100644})())
    app = App(project)
    assert app.settings()["suggested"] == {"cpu": "sam2.1_hiera_tiny.pt", "cuda": None}  # the GPU not tested yet
    app.gpu_check = {"ok": True, "total_mb": 4096}
    assert app.settings()["suggested"] == {"cpu": "sam2.1_hiera_tiny.pt", "cuda": "sam2.1_hiera_base_plus.pt"}


def test_the_reason_ai_is_off_reads_as_one_sentence(project):
    app = App(project)
    app.assist_error = "system check: SAM 2 package: not installed. pip install sam2 (README, Manual install step 2)."
    with pytest.raises(ValueError) as ex:
        app.need_engine()
    assert ".." not in str(ex.value)


def test_after_switching_to_the_cpu_the_gpu_is_not_said_to_run_sam2(tmp_path, monkeypatch):
    """Linux Mint: after tiny on the GPU -> tiny on the CPU the GPU line still said 'SAM 2 runs on it'."""
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    first = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck)
    known = {"ok": True, "name": "RTX 2080", "total_mb": 8192, "cc": "7.5", "tested_at": "09:15:02"}
    on_gpu = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck, gpu_known=known, previous=first)
    assert "SAM 2 runs on it" in next(i for i in on_gpu["items"] if i["key"] == "gpu")["detail"]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: pytest.fail("a refresh starts no child process"))
    r = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck, previous=on_gpu, reuse_probe=True)
    g = next(i for i in r["items"] if i["key"] == "gpu")
    assert g["status"] == "ok" and "SAM 2 runs on it" not in g["detail"]
    assert "passed at 09:15:02" in g["detail"] and "CPU is chosen" in g["detail"] and not r["gpu"].get("in_use")


def test_with_the_cpu_chosen_memory_is_judged_by_the_cpu_figures(tmp_path, monkeypatch):
    """Mint and the 1050 Ti: tiny on the CPU showed the GPU's 2.5 GB; it peaked at 3.1-4.7 GB there."""
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result())
    monkeypatch.setattr(envcheck, "memory_gb", lambda: (32.0, 20.0))
    first = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck)
    known = {"ok": True, "name": "RTX 2080", "total_mb": 8192, "cc": "7.5", "tested_at": "09:15:02"}
    on_gpu = real_run_check(tmp_path, want_gpu=True, checkpoint=ck[0], checkpoints=ck, gpu_known=known, previous=first)
    ram = lambda r: next(i for i in r["items"] if i["key"] == "ram")["detail"]  # noqa: E731
    assert "about 2.5 GB" in ram(on_gpu)
    r = real_run_check(tmp_path, want_gpu=False, checkpoint=ck[0], checkpoints=ck, previous=on_gpu, reuse_probe=True)
    assert "about 4.0 GB" in ram(r) and not any(i["key"] in ("gpumem", "gpufree") for i in r["items"])


def test_check_again_tests_the_gpu_only_when_it_is_chosen(project, monkeypatch):
    """The 1050 Ti laptop: on the CPU, Check again started a child that opened the GPU."""
    app = App(project)
    asked = []
    monkeypatch.setattr(app, "run_check", lambda want_gpu, checkpoint=None, refresh=False: asked.append(want_gpu))
    monkeypatch.setattr(app, "settings", lambda: {})
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(body):
        req = urllib.request.Request(base + "/api/envcheck", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Host": "127.0.0.1"})
        urllib.request.urlopen(req).read()

    dev = lambda t: type("E", (), {"device": type("D", (), {"type": t})()})()  # noqa: E731
    try:
        app.engine = dev("cpu")
        call({})                       # no device named: the one SAM 2 runs on
        call({"gpu": True})            # GPU selected in the dialog
        call({"gpu": False})
        app.engine = dev("cuda")
        call({})
        app.engine, app.want["device"] = None, "cpu"   # AI off, last used on the CPU
        call({})
        app.engine, app.gpu_failed = dev("cuda"), True   # a GPU that failed is never tested again
        call({"gpu": True})
    finally:
        srv.shutdown()
    assert asked == [False, True, False, True, False, False]


def test_switching_checkpoint_frees_the_old_model(project):
    """Jetson: after large -> small the process stayed about 1 GB above a fresh small."""
    import threading as _th
    from semilabel.engine import Engine
    eng = object.__new__(Engine)
    eng.lock = _th.RLock()
    eng._feats, eng._logits, eng._windows, eng._images = {"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}
    eng.decoders, eng.model, eng.predictor = {"zero-shot": object()}, object(), object()
    eng.device = type("D", (), {"type": "cpu"})()
    app = App(project)
    app.engine = eng
    app.unload_ai()
    assert app.engine is None and eng.model is None and eng.predictor is None
    assert not (eng._feats or eng._logits or eng._windows or eng._images or eng.decoders)


def test_a_check_without_the_gpu_hides_it_from_the_child(monkeypatch):
    seen = []
    monkeypatch.setattr(envcheck.subprocess, "run", lambda *a, **k: seen.append(k["env"]) or
                        type("R", (), {"stdout": "", "stderr": "", "returncode": 1})())
    envcheck.probe(False)
    envcheck.probe(True)
    assert seen[0]["CUDA_VISIBLE_DEVICES"] == "" and seen[1].get("CUDA_VISIBLE_DEVICES") == os.environ.get("CUDA_VISIBLE_DEVICES")


# ---- GPU trial --------------------------------------------------------------------------------
_G = {"ok": True, "read_s": 0.05, "click_s": 0.01}   # a GPU: 0.08 s per image (1 read, 3 clicks)


def test_the_gpu_trial_decides_by_resets_failures_and_speed():
    cpu = {"ok": True, "read_s": 0.6, "click_s": 0.02}          # 0.66 s per image: the GPU is 8x faster
    assert gputrial.decide(_G, cpu, 0)["device"] == "cuda"
    reset = gputrial.decide(_G, cpu, 2)                         # the 1050 Ti: a reset, though everything returned
    assert reset["device"] == "cpu" and reset["status"] == "fail" and "reset 2 times" in reset["reason"]
    hung = gputrial.decide({"ok": False, "error": "did not finish within 300 s (stopped at: free memory)"}, cpu, 0)
    assert hung["device"] == "cpu" and hung["status"] == "fail" and "free memory" in hung["reason"]
    slow = gputrial.decide({"ok": True, "read_s": 0.3, "click_s": 0.13}, {"ok": True, "read_s": 0.5, "click_s": 0.1}, 0)
    assert slow["device"] == "cpu" and slow["status"] == "slow" and slow["speedup"] < gputrial.MIN_SPEEDUP
    assert gputrial.decide(_G, None, None)["device"] == "cuda"   # no CPU timing and no log: the GPU worked


def test_a_trial_that_cannot_run_blames_nothing_and_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    monkeypatch.setattr(gputrial, "SETTLE_S", 0)
    monkeypatch.setattr(gputrial, "driver_resets", lambda since: 0)
    broken = {"ok": False, "error": "failed at load: FileNotFoundError"}
    monkeypatch.setattr(gputrial, "_run_half", lambda dev, ck, train, timeout: broken)
    t = gputrial.run_trial("tiny.pt", {"gpu": "X"}, say=lambda s: None)
    assert t["device"] is None and not gputrial.trial_path().exists()
    halves = {"cuda": {"ok": False, "error": "failed at fine-tune: CUDA error: unspecified launch failure"},
              "cpu": {"ok": True, "read_s": 0.6, "click_s": 0.02}}
    asked = []
    monkeypatch.setattr(gputrial, "_run_half", lambda dev, ck, train, timeout: asked.append((dev, train)) or halves[dev])
    t = gputrial.run_trial("tiny.pt", {"gpu": "X"}, say=lambda s: None)
    assert t["device"] == "cpu" and t["status"] == "fail" and asked == [("cuda", True), ("cpu", True)]  # same steps
    assert gputrial.remembered({"gpu": "X"})["status"] == "fail" and gputrial.remembered({"gpu": "Y"}) is None


def test_a_reset_skips_the_cpu_half(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    monkeypatch.setattr(gputrial, "SETTLE_S", 0)
    monkeypatch.setattr(gputrial, "driver_resets", lambda since: 1)
    asked = []
    monkeypatch.setattr(gputrial, "_run_half", lambda dev, *a: asked.append(dev) or _G)
    t = gputrial.run_trial("tiny.pt", {"gpu": "X"}, say=lambda s: None)
    assert asked == ["cuda"] and t["device"] == "cpu" and gputrial.item(t)["status"] == "fail"
    assert "--gpu-trial" in gputrial.item(t)["fix"]


def test_the_trial_runs_once_per_gpu_driver_and_pytorch(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    monkeypatch.setattr(gputrial, "driver_version", lambda: "610.88")
    rep = {"ai": True, "gpu": {"ok": True, "name": "RTX", "total_mb": 8192}, "probe": {"torch": "2.11.0+cu128"}}
    assert real_trial_needed({"ai": True, "gpu": {"ok": False}}) == (None, None)   # a GPU that failed: no trial
    kept, key = real_trial_needed(rep)
    assert kept is None and key["driver"] == "610.88"
    gputrial.save({"device": "cuda", "status": "ok", "reason": "fast", "key": key})
    assert real_trial_needed(rep)[0]["device"] == "cuda" and real_trial_needed(rep)[1] is None
    assert real_trial_needed(rep, force=True) == (None, key)                         # --gpu-trial
    monkeypatch.setattr(gputrial, "driver_version", lambda: "611.02")               # a driver update
    assert real_trial_needed(rep)[0] is None


def test_the_trial_picks_the_starting_device():
    fail = {"device": "cpu", "status": "fail", "reason": "the display driver reset 1 time during the GPU trial"}
    slow = {"device": "cpu", "status": "slow", "reason": "the GPU labels only 1.4x faster than the CPU here"}
    ok = {"device": "cuda", "status": "ok", "reason": "fast"}
    sd = gputrial.start_device
    assert sd(None, None, fail)[0] == "cpu" and sd(None, "cuda", fail)[0] == "cpu"   # over AI settings' GPU
    assert sd("cuda", None, fail)[0] is None and "--device cuda" in sd("cuda", None, fail)[1]
    assert sd(None, None, slow)[0] == "cpu" and sd(None, "cuda", slow)[0] is None    # the GPU chosen stays
    assert sd(None, None, ok) == (None, None) and sd("cpu", None, fail) == (None, None)


def test_driver_resets_are_read_from_the_system_log(monkeypatch):
    seen = []
    def run(cmd, **k):
        seen.append(cmd)
        return type("R", (), {"returncode": 0, "stdout": "<Events><Event xmlns='x'>a</Event><Event xmlns='x'>b</Event>"})()
    monkeypatch.setattr(gputrial.subprocess, "run", run)
    monkeypatch.setattr(gputrial.sys, "platform", "win32")
    assert gputrial.driver_resets(0) == 2 and seen[0][:3] == ["wevtutil", "qe", "System"] and "4101" in seen[0][3]
    monkeypatch.setattr(gputrial.sys, "platform", "linux")
    monkeypatch.setattr(gputrial.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setattr(gputrial.subprocess, "run", lambda cmd, **k: type("R", (), {"returncode": 0, "stdout":
                        "usb 1-1: new device\nNVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus\n"})())
    assert gputrial.driver_resets(0) == 1
    monkeypatch.setattr(gputrial.subprocess, "run", lambda cmd, **k: type("R", (), {"returncode": 1, "stdout": ""})())
    assert gputrial.driver_resets(0) is None   # not readable here: unknown, not zero


def test_the_trial_line_joins_the_system_check(project):
    rep = {"items": [{"key": "gpu", "status": "ok"}], "problems": 0, "fails": 0}
    gputrial.add_item(rep, {"device": "cpu", "status": "slow", "reason": "the GPU labels only 1.4x faster", "when": "today"})
    assert rep["items"][-1]["status"] == "ok" and rep["problems"] == 0 and "AI settings" in rep["items"][-1]["detail"]
    gputrial.add_item(rep, {"device": "cpu", "status": "fail", "reason": "the display driver reset", "when": "today"})
    assert [i["key"] for i in rep["items"]] == ["gpu", "trial"] and rep["problems"] == 1 and rep["fails"] == 1


def test_a_first_switch_to_the_gpu_runs_the_trial_and_falls_back(project, monkeypatch):
    app = App(project)
    app.env, app.gpu_check = {"items": [], "problems": 0, "fails": 0}, {"ok": True, "name": "GTX 1050 Ti"}
    monkeypatch.setattr(gputrial, "needed", lambda rep, force=False: (None, {"gpu": "GTX 1050 Ti"}))
    (project.root / "w").mkdir()
    cks = [str(_zip(project.root / "w" / f"sam2.1_hiera_{s}.pt")) for s in ("base_plus", "tiny")]
    monkeypatch.setattr(C, "list_checkpoints", lambda *a: cks)
    ran = []
    fail = {"device": "cpu", "status": "fail", "reason": "the display driver reset 1 time during the GPU trial",
            "when": "today"}
    monkeypatch.setattr(gputrial, "run_trial", lambda ck, key, **k: ran.append(ck) or fail)
    assert app.trial_before_gpu("cuda") == "cpu"
    assert ran == [cks[1]] and app.want["device"] == "cpu" and project.meta["ai"]["device"] == "cpu"
    assert "CPU" in app.notice and app.env["items"][-1]["key"] == "trial" and app.settings()["trial"]["status"] == "fail"


def test_a_gpu_that_failed_the_trial_stays_closed_until_gpu_or_driver_change(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    assert gputrial.still_failed() is None                      # no trial yet
    gputrial.save({"device": "cpu", "status": "fail", "reason": "the display driver reset 1 time",
                   "key": {"gpu": "NVIDIA GeForce GTX 1050 Ti", "driver": "581.57"}})
    monkeypatch.setattr(gputrial, "gpu_identity", lambda: ("NVIDIA GeForce GTX 1050 Ti", "581.57"))
    assert gputrial.still_failed()["status"] == "fail"
    monkeypatch.setattr(gputrial, "gpu_identity", lambda: (None, None))   # no nvidia-smi: stay on the safe side
    assert gputrial.still_failed() is not None
    monkeypatch.setattr(gputrial, "gpu_identity", lambda: ("NVIDIA GeForce GTX 1050 Ti", "591.44"))  # new driver
    assert gputrial.still_failed() is None
    gputrial.save({"device": "cpu", "status": "slow", "reason": "only 1.4x faster", "key": {}})
    assert gputrial.still_failed() is None                      # slow is not unsafe: the GPU is still tested


def test_the_trial_says_why_it_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    assert gputrial.why({"gpu": "A"}) == "first start on this GPU"
    gputrial.save({"device": "cuda", "status": "ok", "reason": "fast", "key": {"gpu": "A"}})
    assert gputrial.why({"gpu": "A", "driver": "2"}).startswith("the GPU, its driver or PyTorch changed")
    assert gputrial.why({"gpu": "A"}, forced=True) == "asked for with --gpu-trial"


def test_the_cpu_half_reads_two_images_the_gpu_half_three(monkeypatch):
    seen = []
    def fake_run(args, **k):
        seen.append(args[-4:])
        raise OSError("not started in this test")
    monkeypatch.setattr(gputrial.subprocess, "run", fake_run)
    for dev in ("cuda", "cpu"):
        assert gputrial._run_half(dev, "tiny.pt", dev == "cuda", 5)["ok"] is False
    assert seen == [["cuda", "tiny.pt", "1", "3"], ["cpu", "tiny.pt", "0", "2"]]


def test_check_with_device_cpu_leaves_the_gpu_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    asked = []
    def passing(*_a, **k):
        asked.append(k.get("want_gpu"))
        return {"items": [], "ai": True, "ai_reason": None, "gpu": None, "recommended": None, "seconds": 0.0,
                "checked": "now", "problems": 0}
    monkeypatch.setattr(envcheck, "run_check", passing)
    assert envcheck.main_check(None, device="cpu") == 0
    assert envcheck.main_check(None) == 0
    assert envcheck.main_check(None, gpu_trial=True, device="cpu") == 0   # --gpu-trial asks for the GPU
    assert asked == [False, True, True]


def test_a_refresh_keeps_the_time_of_the_check(project, monkeypatch):
    app = App(project)
    app.env = {"items": [], "problems": 0, "fails": 0, "seconds": 12.8, "checked": "2026-12-22 01:00:14"}
    rep = app.run_check(want_gpu=False, refresh=True)   # only files, memory and disk looked at again
    assert (rep["seconds"], rep["checked"]) == (12.8, "2026-12-22 01:00:14")
    rep = app.run_check(want_gpu=False)                 # a real check has its own time
    assert (rep["seconds"], rep["checked"]) == (0.0, "now")


def test_a_gpu_left_closed_says_how_to_test_it_and_where_sam2_runs(tmp_path, monkeypatch):
    ck = [_zip(tmp_path / "sam2.1_hiera_tiny.pt")]
    def check(want_gpu, hint=None, **over):
        monkeypatch.setattr(envcheck, "probe", lambda *a, **k: _probe_result(**over))
        r = real_run_check(tmp_path, want_gpu=want_gpu, checkpoints=ck, gpu_off_hint=hint)
        return r, next(i for i in r["items"] if i["key"] == "gpu"), envcheck.report_lines(r)
    r, gpu, lines = check(False)                      # the page: the CPU chosen in AI settings
    assert gpu["fix"] == "Choose the GPU in AI settings to test it." and r["on_cpu"]
    assert lines[-1] == "  => SAM 2 runs on the CPU."
    r, gpu, lines = check(False, "Run semilabel --check without --device cpu to test it.")   # the command line
    assert "without --device cpu" in gpu["fix"] and lines[-1] == "  => SAM 2 runs on the CPU."
    monkeypatch.setattr(envcheck, "has_nvidia_driver", lambda: True)   # an NVIDIA GPU, but the CPU build of PyTorch
    r, gpu, lines = check(False, "Run it without --device cpu.", torch="2.9.1+cpu", cuda_build=None)   # no GPU to choose
    assert "CPU-only build" in gpu["detail"] and "pytorch.org" in gpu["fix"] and "--device" not in gpu["fix"]
    assert "Nothing to do" in gpu["fix"]
    monkeypatch.setattr(envcheck, "has_nvidia_driver", lambda: False)  # no NVIDIA GPU at all: nothing to repair
    r, gpu, lines = check(False, "Run it without --device cpu.", torch="2.9.1+cpu", cuda_build=None)
    assert "no NVIDIA GPU found" in gpu["detail"] and gpu["fix"] == ""
    assert lines[-1] == "  => SAM 2 runs on the CPU."


def test_check_tells_the_command_line_how_to_test_the_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    hints = []
    def passing(*_a, **k):
        hints.append(k.get("gpu_off_hint"))
        return {"items": [], "ai": True, "ai_reason": None, "gpu": None, "recommended": None, "seconds": 0.0,
                "checked": "now", "problems": 0}
    monkeypatch.setattr(envcheck, "run_check", passing)
    envcheck.main_check(None, device="cpu")
    assert "without --device cpu" in hints[0] and "AI settings" not in hints[0]


def test_a_better_checkpoint_not_downloaded_is_named_with_its_link():
    big = {"ok": True, "name": "RTX", "total_mb": 24576, "integrated": False}
    d = envcheck.better_download(["w/sam2.1_hiera_large.pt"], None, 30.0)   # the CPU with only large
    assert d["name"] == "sam2.1_hiera_tiny.pt" and d["device"] == "CPU" and d["mb"] == 149
    assert d["url"].endswith("/092824/sam2.1_hiera_tiny.pt")
    assert envcheck.better_download(["w/sam2.1_hiera_small.pt"], None, 30.0) is None   # small is fine on the CPU
    d = envcheck.better_download(["w/sam2.1_hiera_tiny.pt"], big, 30.0)            # a big GPU with only tiny
    assert d["name"] == "sam2.1_hiera_large.pt" and d["device"] == "GPU"
    assert envcheck.better_download(["w/sam2.1_hiera_large.pt"], big, 30.0) is None
    d = envcheck.better_download([], None, 30.0)                                    # nothing downloaded yet
    assert d["name"] == "sam2.1_hiera_tiny.pt" and "no checkpoint" in d["why"]
    line = envcheck.download_line(d)
    assert line.startswith("To use SAM 2 on this computer's CPU, download sam2.1_hiera_tiny.pt (149 MB)")
    assert d["url"] in line and "weights folder" in line and "Better" not in line
    line = envcheck.download_line(envcheck.better_download(["w/sam2.1_hiera_large.pt"], None, 30.0))
    assert line.startswith("Better for this computer's CPU: sam2.1_hiera_tiny.pt") and "weights folder" in line


def test_the_memory_warning_shows_the_room_to_spare(tmp_path, monkeypatch):
    ram = _ram(tmp_path, monkeypatch, "tiny", 7.4, 4.4)   # what a Jetson reported: 4.4 GB free, tiny needs 4.0 + 0.5
    assert ram["status"] == "warn" and "plus 0.5 GB to spare (4.5 GB)" in ram["detail"]


def test_too_large_checkpoints_on_a_small_or_shared_gpu_name_a_smaller_download():
    jetson = {"ok": True, "name": "Orin", "total_mb": 7600, "integrated": True}
    d = envcheck.better_download(["w/sam2.1_hiera_large.pt"], jetson, 6.0)
    assert d["name"] == "sam2.1_hiera_small.pt" and "too large" in d["why"]
    small_gpu = {"ok": True, "name": "GTX 1050 Ti", "total_mb": 4096, "integrated": False}
    d = envcheck.better_download(["w/sam2.1_hiera_large.pt"], small_gpu, 20.0)
    assert d and envcheck._rank(d["name"]) < envcheck._rank("sam2.1_hiera_large.pt")
    d = envcheck.better_download(["w/sam2.1_hiera_tiny.pt", "w/sam2.1_hiera_large.pt"], jetson, 6.0)
    assert d["name"] == "sam2.1_hiera_small.pt" and "better masks" in d["why"]   # tiny fits, small fits better
    assert envcheck.better_download(["w/sam2.1_hiera_small.pt"], jetson, 6.0) is None


def test_the_memory_hint_names_only_smaller_sizes():
    adv = {"suggest": None, "smallest": False, "size": "small"}
    assert "download tiny)" in envcheck.memory_fix(adv) and "small" not in envcheck.memory_fix(adv).split("download")[1]
    assert "download tiny or small)" in envcheck.memory_fix(dict(adv, size="large"))


def _steps(monkeypatch, halves, resets=0):
    asked = []
    monkeypatch.setattr(gputrial, "SETTLE_S", 0)
    monkeypatch.setattr(gputrial, "driver_resets", lambda since: resets)
    monkeypatch.setattr(gputrial, "_run_half", lambda dev, ck, train, timeout, n=None: asked.append(Path(ck).name) or halves[Path(ck).name])
    return asked


def test_larger_checkpoints_are_tried_one_by_one_and_the_first_that_fails_stops_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    ok = lambda read, click, peak: {"ok": True, "read_s": read, "click_s": click, "peak_mb": peak}  # noqa: E731
    halves = {"sam2.1_hiera_small.pt": ok(0.02, 0.03, 1500),
              "sam2.1_hiera_base_plus.pt": {"ok": False, "error": "failed at fine-tune: CUDA out of memory. Tried to allocate"},
              "sam2.1_hiera_large.pt": ok(0.03, 0.1, 3000)}
    asked = _steps(monkeypatch, halves)
    t = {"device": "cuda", "status": "ok", "reason": "fast", "checkpoint": "sam2.1_hiera_tiny.pt",
         "best": "sam2.1_hiera_tiny.pt", "key": {"total_mb": 8192}}
    gpu = {"ok": True, "total_mb": 8192}
    t = gputrial.step_up(t, [f"w/sam2.1_hiera_{s}.pt" for s in ("large", "small", "base_plus")], gpu, say=lambda s: None)
    assert asked == ["sam2.1_hiera_small.pt", "sam2.1_hiera_base_plus.pt"]          # smallest first; large not tried
    assert t["best"] == "sam2.1_hiera_small.pt" and t["device"] == "cuda"
    assert "out of memory" in t["steps"][1]["reason"] and gputrial.cap_rank(t) == envcheck._rank("x_base_plus.pt")
    assert gputrial.untried(t, ["w/sam2.1_hiera_large.pt"]) == []                  # a size failed: none larger tried
    cks = [f"w/sam2.1_hiera_{s}.pt" for s in ("tiny", "small", "base_plus", "large")]
    assert Path(envcheck.recommend(cks, gpu, 30.0, t)).name == "sam2.1_hiera_small.pt"  # the table alone says large
    assert "largest checkpoint that passed: sam2.1_hiera_small.pt" in gputrial.summary(t)
    assert gputrial.last()["best"] == "sam2.1_hiera_small.pt"                        # kept


def test_a_step_that_is_slow_or_leaves_no_room_stops_and_a_reset_closes_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    base = {"device": "cuda", "status": "ok", "reason": "fast", "checkpoint": "sam2.1_hiera_tiny.pt",
            "best": "sam2.1_hiera_tiny.pt", "key": {}}
    _steps(monkeypatch, {"sam2.1_hiera_small.pt": {"ok": True, "read_s": 1.0, "click_s": 0.3, "peak_mb": 900}})
    t = gputrial.step_up(dict(base), ["w/sam2.1_hiera_small.pt"], {"ok": True, "total_mb": 4096}, say=lambda s: None)
    assert not t["steps"][0]["ok"] and "too slow" in t["steps"][0]["reason"] and t["best"] == "sam2.1_hiera_tiny.pt"
    _steps(monkeypatch, {"sam2.1_hiera_small.pt": {"ok": True, "read_s": 0.1, "click_s": 0.05, "peak_mb": 3000}})
    t = gputrial.step_up(dict(base), ["w/sam2.1_hiera_small.pt"], {"ok": True, "total_mb": 4096}, say=lambda s: None)
    assert "too little room" in t["steps"][0]["reason"]
    _steps(monkeypatch, {"sam2.1_hiera_small.pt": {"ok": True, "read_s": 0.1, "click_s": 0.05, "peak_mb": 900}}, resets=1)
    t = gputrial.step_up(dict(base), ["w/sam2.1_hiera_small.pt"], {"ok": True, "total_mb": 4096}, say=lambda s: None)
    assert t["device"] == "cpu" and t["status"] == "fail" and "reset" in t["reason"] and "small" in t["reason"]


def test_a_shared_gpu_tries_no_further_than_small_and_new_downloads_are_tried_later(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    ok = {"ok": True, "read_s": 0.05, "click_s": 0.05, "peak_mb": 1000}
    asked = _steps(monkeypatch, {"sam2.1_hiera_small.pt": ok, "sam2.1_hiera_base_plus.pt": ok, "sam2.1_hiera_large.pt": ok})
    t = {"device": "cuda", "status": "ok", "reason": "fast", "checkpoint": "sam2.1_hiera_tiny.pt",
         "best": "sam2.1_hiera_tiny.pt", "key": {}, "shared": True}
    t = gputrial.step_up(t, [f"w/sam2.1_hiera_{s}.pt" for s in ("small", "large")], {"ok": True, "integrated": True,
                                                                                    "total_mb": 7600}, say=lambda s: None)
    assert asked == ["sam2.1_hiera_small.pt"] and t["best"] == "sam2.1_hiera_small.pt"
    assert gputrial.untried(t, ["w/sam2.1_hiera_large.pt"]) == []                   # never larger than small there
    t2 = dict(t, shared=False)
    assert gputrial.untried(t2, ["w/sam2.1_hiera_small.pt", "w/sam2.1_hiera_base_plus.pt"]) == ["w/sam2.1_hiera_base_plus.pt"]


def test_a_trial_that_runs_out_of_memory_does_not_close_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    d = gputrial.decide({"ok": False, "error": "failed at fine-tune: torch.OutOfMemoryError: CUDA out of memory"},
                        {"ok": True, "read_s": 2.0, "click_s": 0.02}, 0)
    assert d["device"] == "cpu" and d["status"] == "memory"
    it = gputrial.item(dict(d, reason="the GPU ran out of memory with sam2.1_hiera_large.pt", when="today",
                            checkpoint="sam2.1_hiera_large.pt"))
    assert it["status"] == "warn" and "tiny or small or base_plus" in it["fix"]
    it = gputrial.item(dict(d, reason="x", when="today", checkpoint="sam2.1_hiera_tiny.pt"))
    assert "use the CPU" in it["fix"]
    busy = gputrial.decide({"ok": False, "error": "CUDA out of memory", "free_mb": 3000, "total_mb": 24000}, None, 0)
    assert busy["busy"] and "other programs held 20.5 GB of its 23.4 GB" in busy["reason"]
    assert "Close the programs" in gputrial.memory_fix(dict(busy, checkpoint="sam2.1_hiera_tiny.pt"))
    gputrial.save(dict(d, key={}))
    assert gputrial.still_failed() is None


def test_ai_settings_looks_at_the_checkpoints_again_after_one_is_added(project, monkeypatch):
    app = App(project)
    app.env, app._env_ckpts = {"items": [], "problems": 0, "fails": 0}, ()
    calls = []
    monkeypatch.setattr(app, "run_check", lambda **k: calls.append(k) or app.env)
    (project.root / "w").mkdir()
    ck = str(_zip(project.root / "w" / "sam2.1_hiera_tiny.pt"))
    monkeypatch.setattr(C, "list_checkpoints", lambda *a: [ck])
    app.settings()
    assert len(calls) == 1 and calls[0]["refresh"] is True and calls[0]["want_gpu"] is False


def test_a_project_folder_from_someone_else_cannot_put_script_into_the_page(project):
    meta = json.loads(project.meta_path.read_text(encoding="utf-8"))
    meta["classes"] = [{"id": 1, "name": "<img src=x onerror=alert(1)>", "color": "red\"><script>alert(1)</script>"},
                       {"id": "2", "name": "b", "color": "#00ff00"}]
    meta["sets"] = ["manual", "assist", "../evil", "nul", "ok\n"]
    project.meta_path.write_text(json.dumps(meta), encoding="utf-8")
    ann = project.ann_path("manual", project.image_names()[0])
    a = json.loads(ann.read_text(encoding="utf-8"))
    a["objects"][0].update(tool="<script>alert(1)</script>", clicks="9<b>", time_s="nan")
    a["time_s"] = 1e999
    ann.write_text(json.dumps(a), encoding="utf-8")
    p = Project(project.root)
    assert [c["color"] for c in p.classes][1] == "#00ff00" and p.classes[0]["color"].startswith("#") \
        and len(p.classes[0]["color"]) == 7 and p.classes[1]["id"] == 2
    assert p.sets == ["manual", "assist"]
    got = p.load_ann("manual", p.image_names()[0])
    assert got["time_s"] == 0.0 and all(o["tool"] in ("polygon", "brush", "click", "box") for o in got["objects"])
    assert all(isinstance(o["clicks"], int) for o in got["objects"]) and len(got["objects"]) == len(a["objects"]) - 1
    json.dumps(got, allow_nan=False)


def test_set_names_the_system_cannot_use_are_refused(project):
    from semilabel.store import safe_name
    for bad in ("abc\n", "nul", "CON.txt", "com1", "a ", "a.", "x/y"):
        with pytest.raises(ValueError):
            safe_name(bad)
    assert safe_name("console") == "console" and safe_name("v1.2") == "v1.2"
    with pytest.raises(ValueError):
        project.add_set("lpt1")
    assert "lpt1" not in project.sets


def test_times_from_the_page_must_be_finite(project):
    name = project.image_names()[2]
    gt = project.load_gt(name)
    c = int([v for v in np.unique(gt) if v][0])
    ann = project.save_ann("assist", name, [{"class_id": c, "tool": "click", "time_s": float("inf"), "clicks": 1,
                                            "rle": M.rle_encode(gt == c)}], done=False, add_time_s=1e999)
    assert ann["time_s"] == 0.0 and ann["objects"][0]["time_s"] == 0.0
    project.add_time("assist", name, float("nan"))
    json.dumps(project.load_ann("assist", name), allow_nan=False)


def test_an_unreadable_image_is_listed_apart_and_the_project_still_opens(project):
    (project.root / "images" / "broken.png").write_bytes(b"not an image")
    names = [m["name"] for m in project.summary()]
    assert "broken.png" not in names and len(names) == 3
    assert "broken.png" in project.unreadable_images()
    info = App(project).info()
    assert "broken.png" in info["unreadable"]


def test_only_the_listed_image_formats_are_decoded(project, tmp_path, monkeypatch):
    """A file of another format under an image name is refused, not handed to that format's decoder."""
    import io
    from PIL import Image as PILImage
    from semilabel import store as store_mod
    buf = io.BytesIO()
    PILImage.new("L", (8, 8)).save(buf, format="GIF")
    with pytest.raises(ValueError):
        project.add_image("fake.png", buf.getvalue())
    assert not (project.root / "images" / "fake.png").exists()
    (project.root / "images" / "fake2.png").write_bytes(buf.getvalue())
    project._names_cache = None
    assert "fake2.png" not in [m["name"] for m in project.summary()]
    assert "fake2.png" in project.unreadable_images()
    for fmt, ext in (("PNG", ".png"), ("JPEG", ".jpg"), ("BMP", ".bmp"), ("TIFF", ".tif")):
        f = tmp_path / f"ok{ext}"
        PILImage.new("L", (8, 6)).save(f, format=fmt)
        assert store_mod.load_image(f).shape == (6, 8, 3)


def test_the_trial_is_not_looked_up_twice_when_already_known(monkeypatch):
    from semilabel import gputrial
    monkeypatch.setattr(gputrial, "needed", lambda *a, **k: pytest.fail("needed() was asked again"))
    kept = {"status": "ok", "device": "cuda", "checkpoint": "sam2.1_hiera_tiny.pt", "key": {}, "steps": []}
    monkeypatch.setattr(gputrial, "pending", lambda *a, **k: None)
    assert gputrial.obtain({"gpu": {"ok": True}, "ai": True}, [], known=(kept, None)) is kept


def test_an_unreadable_image_does_not_stop_stats_export_or_fine_tuning(project, tmp_path):
    """One file that is no image in images/ is left out; the labelled images still count, export and train."""
    (project.root / "images" / "not_an_image.png").write_bytes(b"just text")
    project._names_cache = None
    assert [a["image"] for a in project.labelled("manual")] == project.image_names()[:2]
    why = project.unreadable_images()["not_an_image.png"]
    assert why == "not a PNG, JPEG, BMP or TIFF image"
    assert stats.compute(project)  # raised UnidentifiedImageError before
    assert X.export(project, "manual", ["coco"], out_root=tmp_path / "exp")
    info = App(project).info()
    assert "not_an_image.png" in info["unreadable"]


def test_a_jetson_out_of_memory_error_is_read_as_out_of_memory(tmp_path, monkeypatch):
    """On a Jetson PyTorch stops at an NVML check instead of saying "out of memory": the GPU is not closed for it."""
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    err = ('the GPU trial failed at click 1: RuntimeError: NVML_SUCCESS == r INTERNAL ASSERT FAILED at '
           '"/opt/pytorch/c10/cuda/CUDACachingAllocator.cpp":1131, please report a bug to PyTorch.')
    assert gputrial.is_oom(err) and gputrial.is_oom("NvMapMemAllocInternalTagged: 1075072515 error 12")
    assert gputrial.is_oom("CUDA out of memory") and not gputrial.is_oom("CUDA error: unspecified launch failure")
    d = gputrial.decide({"ok": False, "error": err, "free_mb": 2624, "total_mb": 7600}, {"ok": True}, 0)
    assert d["status"] == "memory" and d["device"] == "cpu" and d["busy"] and "other programs held" in d["reason"]
    ok, why = gputrial._step_verdict({"ok": False, "error": err, "free_mb": 2624, "total_mb": 7600}, 7600)
    assert not ok and why.startswith("the GPU ran out of memory")


def test_trial_clicks_are_timed_without_the_focus_pass():
    """The focus pass costs the same with every checkpoint and runs only for some masks: it must not decide
    whether a larger checkpoint is "too slow" (a Jetson rejected small for it)."""
    src = gputrial._CHILD
    assert "focus = k == 3 and dev != \"cpu\"" in src and "focused.append" in src and "focus_click_s" in src
    ok, why = gputrial._step_verdict({"ok": True, "read_s": 0.47, "click_s": 0.058, "focus_click_s": 0.53, "peak_mb": 1284}, 7600)
    assert ok, why


def test_the_address_printed_for_every_interface_is_one_that_opens(monkeypatch):
    from semilabel import server as server_mod
    ip = server_mod.lan_address()
    assert ip is None or (ip.count(".") == 3 and not ip.startswith("127.") and ip != "0.0.0.0")


def test_the_gpu_test_reads_a_jetson_out_of_memory_error_as_memory_not_driver(tmp_path, monkeypatch):
    err = ('RuntimeError: NVML_SUCCESS == r INTERNAL ASSERT FAILED at "/opt/pytorch/c10/cuda/'
           'CUDACachingAllocator.cpp":1131, please report a bug to PyTorch.')
    gpu = {"name": "Orin", "total_mb": 7600, "cc": "8.7", "integrated": True, "free_mb": 1700}
    rep = _probe_result(gpu_present=True, gpu=gpu, steps=dict(_probe_result()["steps"], gpu={"ok": False, "error": err}))
    monkeypatch.setattr(envcheck, "probe", lambda *a, **k: rep)
    r = real_run_check(tmp_path, want_gpu=True, checkpoints=[_zip(tmp_path / "sam2_my.pt")])
    it = next(i for i in r["items"] if i["key"] == "gpu")
    assert it["status"] == "fail" and "ran out of memory" in it["detail"], it
    assert "driver" not in it["fix"] and "Close other programs" in it["fix"]


def test_trial_times_a_focus_click_only_when_the_focus_pass_ran():
    src = gputrial._CHILD
    assert 'if focus and out.get("focus"):' in src


def test_fine_tuning_leaves_out_an_image_cut_short_and_names_it():
    import inspect
    from semilabel import finetune as F
    src = inspect.getsource(F)
    assert "skipped.append(n)" in src and "self.status.update(skipped=list(skipped))" in src
    assert "none of the labelled images could be read" in src
    # nothing to train on is told in one line, not as a traceback
    assert src.index("except NothingToTrain") < src.index("traceback.print_exc()")
    js = (Path(__file__).parents[1] / "semilabel" / "static" / "app.js").read_text(encoding="utf-8")
    assert "st.state === 'error' && (st.skipped || []).length) refreshUnreadable()" in js
    assert "if (ftRefresh && $('#ftCount')) ftRefresh();" in js


def test_an_image_cut_short_is_listed_as_unreadable_once_it_failed_to_load(project):
    """An interrupted copy: the header reads, the pixels do not. After the first failed read it is left out like
    any unreadable file, until the file is replaced."""
    name = project.image_names()[0]
    path = project.image_path(name)
    good = path.read_bytes()
    path.write_bytes(good[:int(len(good) * 0.4)])
    project._size_cache.clear()
    assert name in [m["name"] for m in project.summary()]  # the header alone looks fine
    from semilabel.store import DamagedImage
    with pytest.raises(DamagedImage) as err:
        project.load_image(name)
    assert err.value.name == name and str(err.value).startswith("damaged")
    project.add_time("manual", name, 5.0)  # the page still has it open: no error, no time kept
    assert name not in [m["name"] for m in project.summary()]
    assert project.unreadable_images()[name].startswith("damaged")
    assert name not in [a["image"] for a in project.labelled("manual")]
    assert stats.compute(project)
    time.sleep(0.05)
    mt = path.stat().st_mtime_ns
    path.write_bytes(good)  # replaced with a good file, even one carrying the same time: back in the list
    os.utime(path, ns=(mt, mt))
    assert name in [m["name"] for m in project.summary()] and project.load_image(name).ndim == 3


def test_a_damaged_image_gives_a_plain_error_without_a_traceback(project, capsys):
    """The thumbnail of an image cut short: a 400 that names it and flags it, one log line, then it is listed."""
    import urllib.error
    import urllib.request
    name = project.image_names()[2]
    path = project.image_path(name)
    data = path.read_bytes()
    path.write_bytes(data[:int(len(data) * 0.4)])
    project._size_cache.clear()
    server, base = _serve(project)
    try:
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{base}/api/thumb?name={name}")
        body = json.loads(err.value.read())
        assert err.value.code == 400 and body["unreadable"] == name and name in body["error"]
        info = json.loads(urllib.request.urlopen(f"{base}/api/project").read())
        assert name in info["unreadable"] and name not in [m["name"] for m in info["images"]]
    finally:
        server.shutdown()
    out = capsys.readouterr()
    assert "Traceback" not in out.out + out.err


def test_cublas_alloc_failure_is_out_of_memory():
    err = "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    assert gputrial.is_oom(err)
    from semilabel.engine import _out_of_memory
    assert _out_of_memory(err)


def _serve(project, host="127.0.0.1"):
    server = make_server(App(project), host=host, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


def test_every_reply_carries_the_security_headers_and_a_bad_length_is_refused(project):
    import socket
    server, base = _serve(project)
    try:
        with urllib.request.urlopen(base + "/") as r:
            assert "default-src 'self'" in r.headers["Content-Security-Policy"]
            assert r.headers["X-Content-Type-Options"] == "nosniff"
        s = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
        s.sendall(b"POST /api/set HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\n\r\n")
        assert b" 400 " in s.recv(4096).split(b"\r\n")[0] + b" "
        s.close()
    finally:
        server.shutdown(); server.server_close()


def test_a_non_local_address_needs_the_key_printed_at_start(project):
    server, base = _serve(project, host="127.0.0.2")   # not a local name: treated like another computer's address
    server.RequestHandlerClass.token = "k3y"
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            opener.open(base + "/api/project")
        assert e.value.code == 403
        with pytest.raises(urllib.error.HTTPError):
            opener.open(base + "/?token=wrong")
        for bad in ("/?token=%C3%A9", "/api/project?token=%E4%B8%AD"):   # not ASCII: refused like any wrong key, no error
            with pytest.raises(urllib.error.HTTPError) as e:
                opener.open(base + bad)
            assert e.value.code == 403
        req = urllib.request.Request(base + "/api/project", headers={"Cookie": f"sl_token_{server.server_address[1]}=\xe9"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403
        with opener.open(base + "/?token=k3y") as r:        # redirected to /, the key kept as a cookie
            assert r.status == 200 and r.geturl().endswith("/")
        with opener.open(base + "/api/project") as r:
            assert json.loads(r.read())["name"] == project.root.name
    finally:
        server.shutdown(); server.server_close()


def test_a_size_between_the_best_and_one_that_failed_is_tried_later(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    t = {"device": "cuda", "status": "ok", "checkpoint": "sam2.1_hiera_tiny.pt", "best": "sam2.1_hiera_tiny.pt", "key": {},
         "steps": [{"size": "large", "name": "sam2.1_hiera_large.pt", "ok": False, "reason": "too slow"}]}
    cks = [f"w/sam2.1_hiera_{s}.pt" for s in ("tiny", "base_plus", "large")]
    assert gputrial.untried(t, cks) == ["w/sam2.1_hiera_base_plus.pt"]
    assert gputrial.pending(t, None, cks) == "step"
    ok = {"ok": True, "read_s": 0.05, "click_s": 0.05, "peak_mb": 1000}
    _steps(monkeypatch, {"sam2.1_hiera_base_plus.pt": ok})
    t = gputrial.step_up(t, gputrial.untried(t, cks), {"ok": True, "total_mb": 8192}, say=lambda s: None)
    assert t["best"] == "sam2.1_hiera_base_plus.pt" and gputrial.cap_rank(t) == 3 and gputrial.untried(t, cks) == []
    d = envcheck.better_download(["w/sam2.1_hiera_tiny.pt", "w/sam2.1_hiera_large.pt"],
                                 {"ok": True, "total_mb": 24000}, 30.0, dict(t, best="sam2.1_hiera_tiny.pt",
                                                                             steps=t["steps"][:1]))
    assert d["name"] == "sam2.1_hiera_base_plus.pt"                      # large failed: the next size down


def test_a_size_that_ran_out_of_memory_while_the_gpu_was_busy_is_tried_again_once_it_is_freer(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    t = {"device": "cuda", "status": "ok", "checkpoint": "sam2.1_hiera_tiny.pt", "best": "sam2.1_hiera_tiny.pt", "key": {},
         "steps": [{"size": "small", "name": "sam2.1_hiera_small.pt", "ok": False, "busy": True, "free_mb": 2000,
                    "reason": "the GPU ran out of memory while other programs held 20 GB"}]}
    cks = ["w/sam2.1_hiera_tiny.pt", "w/sam2.1_hiera_small.pt"]
    assert gputrial.untried(t, cks, now_free=2500) == []
    assert gputrial.untried(t, cks, now_free=4000) == ["w/sam2.1_hiera_small.pt"]
    monkeypatch.setattr(gputrial, "gpu_free_mb", lambda shared=False: 4000)
    assert gputrial.pending(t, None, cks) == "step"


def test_a_trial_that_ran_out_of_memory_runs_again_when_a_smaller_checkpoint_is_there(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    kept = {"device": "cpu", "status": "memory", "checkpoint": "sam2.1_hiera_small.pt", "reason": "oom", "key": {"gpu": "g"},
            "gpu_half": {"ok": False}}
    assert gputrial.cap_rank(kept) == 1
    assert gputrial.pending(kept, None, ["w/sam2.1_hiera_small.pt"]) is None
    assert gputrial.pending(kept, None, ["w/sam2.1_hiera_tiny.pt", "w/sam2.1_hiera_small.pt"]) == "new"
    assert gputrial.start_device(None, "cuda", kept)[0] == "cpu"              # not loaded on the GPU again
    gputrial.save(dict(kept, status="fail", device="cpu", reason="the GPU trial failed: CUDA out of memory"))
    assert gputrial.still_failed() is None                                    # an old out-of-memory failure


def test_a_larger_size_that_hangs_fails_the_whole_trial(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMILABEL_HOME", str(tmp_path))
    _steps(monkeypatch, {"sam2.1_hiera_small.pt": {"ok": False, "hung": True, "error": "did not finish within 300 s"}})
    t = {"device": "cuda", "status": "ok", "checkpoint": "sam2.1_hiera_tiny.pt", "best": "sam2.1_hiera_tiny.pt", "key": {}}
    t = gputrial.step_up(t, ["w/sam2.1_hiera_small.pt"], {"ok": True, "total_mb": 8192}, say=lambda s: None)
    assert t["device"] == "cpu" and t["status"] == "fail" and "did not finish" in t["reason"]


def test_a_refresh_after_the_trial_at_start_shows_the_gpu_line_again(project, monkeypatch):
    calls = []
    fake = {"python": "3.11", "torch": "2.11", "cuda_build": True, "gpu_present": True, "sam2": True,
            "gpu": {"name": "RTX", "total_mb": 24564, "cc": "8.9"},
            "steps": {k: {"ok": True, "s": 0.1} for k in ("torch", "numpy", "cpu", "sam2", "gpu")}}
    def probe(want_gpu, *a, **k):  # like the real one: the GPU is tested only when asked for
        calls.append(want_gpu)
        return dict(fake, steps={s: v for s, v in fake["steps"].items() if want_gpu or s != "gpu"})
    monkeypatch.setattr(envcheck, "probe", probe)
    monkeypatch.setattr(envcheck, "run_check", real_run_check)
    app = App(project)
    app.run_check(want_gpu=True)
    rep = app.run_check(want_gpu=True, refresh=True)           # what start-up does after the GPU trial
    assert len(calls) == 1 and rep["gpu"]["ok"] and "24.0 GB" in next(i for i in rep["items"] if i["key"] == "gpu")["detail"]
    app.run_check(want_gpu=False)
    app.run_check(want_gpu=True, refresh=True)                 # a CPU check before: the GPU must be probed
    assert len(calls) == 3


def _installer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sl_install", Path(__file__).parents[1] / "install.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_installer_picks_the_pytorch_build_and_checkpoint_from_the_gpu():
    ins = _installer()
    new = {"name": "NVIDIA GeForce RTX 4090", "driver": "581.29", "memory_mb": 24564}
    assert ins.choose_index(new).endswith("/cu128") and ins.choose_checkpoint(new) == "large"
    assert ins.choose_index(dict(new, driver="566.03")).endswith("/cu126")
    assert ins.choose_index(dict(new, driver="537.13"), python=(3, 12)).endswith("/cu118")
    assert ins.choose_index(dict(new, driver="537.13"), python=(3, 14)).endswith("/cpu")   # no cu118 wheels for 3.14
    # the checkpoint offered after the install is one this computer can use, and not the one just installed
    offer = lambda on_gpu, jetson, size: next(s for s in ins.more_checkpoints(on_gpu, jetson) if s != size)
    assert offer(True, True, "small") == "tiny" and offer(False, True, "tiny") == "small"
    assert offer(False, False, "tiny") == "small" and offer(False, False, "small") == "tiny"
    assert offer(True, False, "large") == "base_plus" and offer(True, False, "base_plus") == "large"
    old = {"name": "NVIDIA GeForce GTX 1050 Ti", "driver": "581.29", "memory_mb": 4096}
    assert ins.choose_index(old).endswith("/cu126") and ins.choose_checkpoint(old) == "base_plus"
    assert ins.choose_checkpoint({"name": "NVIDIA GeForce RTX 2060", "driver": "581.29", "memory_mb": 6144}) == "large"
    for gpu in (None, new):  # no GPU, or --cpu: the CPU build and the smallest checkpoint
        assert ins.choose_index(gpu, cpu=True).endswith("/cpu") and ins.choose_checkpoint(gpu, cpu=True) == "tiny"
    assert ins.choose_index(None).endswith("/cpu") and ins.choose_checkpoint(None) == "tiny"
    assert ins.choose_checkpoint(None, jetson=True) == "small"


def test_download_keeps_a_cut_short_file_from_looking_like_a_checkpoint(tmp_path, monkeypatch):
    import io
    import urllib.request
    from semilabel import checkpoints as C

    class Reply(io.BytesIO):
        def __init__(self, data, length):
            super().__init__(data)
            self.headers = {"Content-Length": str(length)}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    said = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: Reply(b"x" * 600, 1000))
    with pytest.raises(OSError, match="stopped at 600 of 1000"):
        C.download("tiny", tmp_path, say=said.append)
    assert not list(tmp_path.glob("*"))  # neither the checkpoint nor the partial file is left
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: Reply(b"x" * 1000, 1000))
    out = C.download("tiny", tmp_path, say=said.append)
    assert out.name == "sam2.1_hiera_tiny.pt" and out.stat().st_size == 1000
    C.download("tiny", tmp_path, say=said.append)  # complete already: not fetched again
    assert "already" in said[-1]
    with pytest.raises(ValueError):
        C.download("huge", tmp_path)
    # only this folder is looked in: a clone that install.py ran in has a real tiny checkpoint of its own
    empty = tmp_path / "started_here"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.setattr(C, "__file__", str(tmp_path / "elsewhere" / "semilabel" / "checkpoints.py"))
    monkeypatch.setenv("SEMILABEL_WEIGHTS", str(tmp_path))
    assert str(out) in C.list_checkpoints()


def test_installer_commands_can_be_pasted_and_a_half_made_environment_is_made_again(tmp_path, monkeypatch):
    ins = _installer()
    line = ins.shown(["python", "-m", "pip", "install", "torch>=2.6,<2.12", "setuptools<82"])
    assert '"torch>=2.6,<2.12"' in line or "'torch>=2.6,<2.12'" in line   # quoted: < and > are not redirections
    assert "setuptools<82" in ins.BUILD_TOOLS and ins.JETSON_TORCH == ["torch==2.8.0", "torchvision==0.23.0"]
    assert ins.AGAIN.split()[0] in ("python", "python3") and ins.AGAIN.endswith("install.py")

    venv = tmp_path / ".venv"
    py = ins.venv_python(venv)
    assert not ins.venv_usable(py) and not ins.in_use(venv)
    made = []

    def fake_run(cmd, what, check=True):   # stands in for `python -m venv`: a complete environment appears
        made.append(what)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"")
        return 0

    usable = iter([False, True])           # before: a python without pip; after making it again: fine
    monkeypatch.setattr(ins, "venv_usable", lambda p: next(usable))
    monkeypatch.setattr(ins, "run", fake_run)
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    (venv / "pyvenv.cfg").write_text("home = x")
    (venv / "leftover.txt").write_text("from the run that stopped")
    ins.make_venv(venv, py)
    assert made and not (venv / "leftover.txt").exists()

    other = tmp_path / "data"              # a folder that is not an environment is never deleted
    other.mkdir()
    (other / "keep.txt").write_text("mine")
    monkeypatch.setattr(ins, "venv_usable", lambda p: False)
    with pytest.raises(SystemExit, match="not a virtual environment"):
        ins.make_venv(other, ins.venv_python(other))
    assert (other / "keep.txt").exists()


def test_download_command_works_without_an_activated_environment(tmp_path, monkeypatch, capsys):
    import shutil
    import sys
    import urllib.request
    from semilabel import checkpoints as C
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    assert C.download_command("large") == "semilabel-download large"
    monkeypatch.setattr(shutil, "which", lambda name: None)      # not on PATH: the environment is not activated
    exe = tmp_path / ("semilabel-download.exe" if os.name == "nt" else "semilabel-download")
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.chdir(tmp_path.parent)
    cmd = C.download_command("tiny")
    assert cmd.endswith("semilabel-download tiny") and tmp_path.name in cmd and not cmd.startswith("semilabel")
    exe.unlink()
    assert C.download_command("tiny") == "python -m semilabel.checkpoints tiny"

    def interrupted(req, timeout=0):
        raise KeyboardInterrupt
    monkeypatch.setattr(urllib.request, "urlopen", interrupted)
    with pytest.raises(SystemExit, match="stopped"):             # Ctrl+C: one line, no traceback
        C.main(["tiny", "--to", str(tmp_path)])


def test_download_command_from_another_folder_is_quoted_only_when_needed(tmp_path, monkeypatch):
    import shutil
    import sys
    from semilabel import checkpoints as C
    monkeypatch.setattr(shutil, "which", lambda name: None)
    for folder, quoted in (("env", False), ("my env", True)):   # PowerShell does not run a quoted path
        scripts = tmp_path / folder
        scripts.mkdir()
        (scripts / ("semilabel-download.exe" if os.name == "nt" else "semilabel-download")).write_bytes(b"")
        monkeypatch.setattr(sys, "executable", str(scripts / "python"))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir(exist_ok=True)
        monkeypatch.chdir(elsewhere)
        cmd = C.download_command("small")
        full = quoted or " " in str(tmp_path)   # the full path: the test folder itself may have a space
        assert cmd.endswith(" small") and cmd.startswith('"') == full and "semilabel-download" in cmd
        assert bool(C.paste_note(cmd)) == (full and os.name == "nt") and not C.paste_note("semilabel-download small")
        # the note is on a line of its own, so the command's line can be copied whole
        assert C.paste_note(cmd)[:1] in ("", "\n") and "\n" not in C.paste_note(cmd, own_line=False)
        monkeypatch.chdir(tmp_path)          # a relative path with a space is quoted too
        assert C.download_command("small").startswith('"') == quoted


def test_installer_replaces_a_cpu_build_only_when_the_gpu_is_wanted(tmp_path, monkeypatch, capsys):
    """Dry run of install.py: which PyTorch step it takes for each state of the environment and each option."""
    import subprocess
    ins = _installer()
    gtx = {"name": "NVIDIA GeForce RTX 3060", "driver": "580.10", "memory_mb": 12288}
    monkeypatch.setattr(ins, "ROOT", tmp_path)
    monkeypatch.setattr(ins, "is_jetson", lambda: False)
    monkeypatch.setattr(ins, "in_use", lambda venv: False)
    monkeypatch.setattr(ins, "make_venv", lambda venv, py: None)
    monkeypatch.setattr(ins, "quiet", lambda cmd: subprocess.CompletedProcess(cmd, 0, "", ""))

    def steps(argv, gpu, version, cpu_build):
        done = []
        monkeypatch.setattr(ins, "find_gpu", lambda: gpu)
        monkeypatch.setattr(ins, "torch_state", lambda py, ask_gpu=True: (version, ask_gpu and version.endswith("cu128")))
        monkeypatch.setattr(ins, "has_cpu_build", lambda py: cpu_build)
        monkeypatch.setattr(ins, "run", lambda cmd, what, check=True: done.append(what) or 0)
        with pytest.raises(SystemExit):
            ins.main(argv + ["--no-demo"])
        return [w for w in done if w.startswith("remove the CPU build")], capsys.readouterr().out

    removed, _ = steps([], gtx, "2.11.0+cpu", True)                 # installed with --cpu earlier, now the GPU
    assert removed
    removed, _ = steps([], gtx, "2.11.0", True)                     # a CPU build whose version has no +cpu
    assert removed
    removed, _ = steps([], gtx, "2.11.0+cu128", False)              # already the CUDA build: nothing to replace
    assert not removed
    removed, _ = steps([], None, "2.11.0+cpu", True)                # no NVIDIA GPU: the CPU build is the right one
    assert not removed
    removed, _ = steps(["--cpu"], gtx, "2.11.0+cpu", True)
    assert not removed
    # --cpu leaves the environment's PyTorch alone whatever --index says, and says so when it is a CUDA build
    removed, _ = steps(["--cpu", "--index", "https://download.pytorch.org/whl/cu126"], gtx, "2.11.0+cpu", True)
    assert not removed
    removed, out = steps(["--cpu"], gtx, "2.11.0+cu128", False)
    assert not removed and "--cpu keeps it" in out and "--device cpu" in out and "largest download" not in out
    # the command that note gives for a new environment must lead to the CPU build: without the --index of this run
    for argv in (["--cpu", "--index", "https://download.pytorch.org/whl/cu128", "--checkpoint", "tiny"],
                 ["--index=https://download.pytorch.org/whl/cu128", "--cpu", "--checkpoint", "tiny"]):
        _, out = steps(argv, gtx, "2.11.0+cu128", False)
        line = next(ln for ln in out.splitlines() if "a new environment gets the CPU build" in ln)
        assert "install.py --cpu --checkpoint tiny --no-demo`" in line and "index" not in line
    with pytest.raises(SystemExit) as e:   # a shortened --index would slip past that filter, so it is not accepted
        ins.main(["--cpu", "--ind", "https://download.pytorch.org/whl/cu128", "--no-demo"])
    assert e.value.code == 2


def test_cpu_choice_never_asks_pytorch_about_the_gpu_and_is_repeated_in_messages(tmp_path, monkeypatch, capsys):
    """--cpu and --device cpu are for a computer whose graphics driver is fragile: asking a CUDA build of
    PyTorch whether a GPU is there already talks to that driver."""
    import subprocess
    import torch
    from semilabel import server as S
    from semilabel.store import Project

    def asked(*a, **k):
        raise AssertionError("PyTorch was asked about the GPU")
    monkeypatch.setattr(torch.cuda, "is_available", asked)
    monkeypatch.setattr(torch.cuda, "device_count", asked)
    monkeypatch.setattr(torch.cuda, "get_device_name", asked)
    app = S.App(Project(tmp_path / "p"))
    app.cpu_only = True
    info = app.gpu_info()
    assert info["available"] is False and "--device cpu" in info["reason"]
    assert app.settings()["gpu"]["available"] is False

    ins = _installer()
    codes = []
    monkeypatch.setattr(ins, "quiet", lambda cmd: codes.append(cmd[-1]) or subprocess.CompletedProcess(cmd, 0, "2.11.0+cu128 False", ""))
    assert ins.torch_state("py", ask_gpu=False) == ("2.11.0+cu128", False) and "is_available" not in codes[-1]
    ins.torch_state("py")
    assert "is_available" in codes[-1]

    # a message that says to run install.py again repeats the options, so that --cpu is not lost
    monkeypatch.setattr(ins, "ROOT", tmp_path)
    monkeypatch.setattr(ins, "is_jetson", lambda: False)
    monkeypatch.setattr(ins, "in_use", lambda venv: False)
    monkeypatch.setattr(ins, "make_venv", lambda venv, py: None)
    monkeypatch.setattr(ins, "find_gpu", asked)                       # --cpu does not look for a GPU either
    monkeypatch.setattr(ins, "has_cpu_build", lambda py: True)
    monkeypatch.setattr(ins, "quiet", lambda cmd: subprocess.CompletedProcess(cmd, 1 if "sam2" in cmd[-1] else 0, "2.11.0+cpu False", ""))
    real_stop = ins.stop

    def run(cmd, what, check=True):
        if what.startswith("SAM 2"):
            real_stop(f"{what} failed (exit code 1). Run `{ins.AGAIN}` again.")
        return 0
    monkeypatch.setattr(ins, "run", run)
    with pytest.raises(SystemExit) as stopped:
        ins.main(["--cpu", "--checkpoint", "tiny"])
    assert "install.py --cpu --checkpoint tiny` again" in str(stopped.value.code)
    with pytest.raises(SystemExit):
        ins.main(["--cpu", "--index", "https://download.pytorch.org/whl/cu126"])
    out = capsys.readouterr().out
    assert "a PyTorch already in the environment is kept" in out
    monkeypatch.setattr(ins, "find_gpu", lambda: None)
    with pytest.raises(SystemExit) as stopped:
        ins.main([])
    assert str(stopped.value.code).rstrip(".").endswith("install.py` again")


def test_device_cpu_closes_the_gpu_for_direct_requests_and_for_fine_tuning(tmp_path, monkeypatch):
    """Started with --device cpu, nothing may open the GPU: not a request sent past the page, not the check,
    and not the optimizer, which asks PyTorch about the GPU at every step."""
    import torch
    from semilabel import envcheck, server as S
    from semilabel.finetune import leave_gpu_alone
    from semilabel.store import Project
    app = S.App(Project(tmp_path / "p"))
    app.cpu_only = True
    seen = []

    def fake_check(root, **k):
        seen.append(k)
        return {"ai": True, "items": [], "gpu": None, "fails": 0, "problems": 0}
    monkeypatch.setattr(envcheck, "run_check", fake_check)
    with pytest.raises(ValueError, match="started with --device cpu"):
        app.apply_settings(True, None, "cuda")
    assert not seen                                        # refused before anything was tested
    app.run_check(want_gpu=True)                           # "Check again" asked for the GPU
    assert seen[-1]["want_gpu"] is False and "without --device cpu" in seen[-1]["gpu_off_hint"]
    app.cpu_only = False
    app.run_check(want_gpu=True)
    assert seen[-1]["want_gpu"] is True and seen[-1]["gpu_off_hint"] is None
    assert "NVIDIA" in S.CPU_ONLY_REASON and "AI settings" not in S.CPU_ONLY_HINT

    def asked():
        raise AssertionError("PyTorch was asked about the GPU")
    w = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([w], lr=0.1)
    leave_gpu_alone(opt, torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", asked)
    (w ** 2).sum().backward()
    opt.step()
    assert float(w.detach()[0]) < 1.0                               # the step still updates the weights
    other = torch.optim.AdamW([w], lr=0.1)
    leave_gpu_alone(other, "cuda")                         # on the GPU the optimizer is left as it is
    assert "_accelerator_graph_capture_health_check" not in vars(other) and "_cuda_graph_capture_health_check" not in vars(other)


def test_installer_quotes_a_command_in_an_environment_whose_name_has_a_space(tmp_path, monkeypatch):
    ins = _installer()
    monkeypatch.setattr(ins, "ROOT", tmp_path)
    plain, spaced = ins.script(tmp_path / ".venv", "semilabel"), ins.script(tmp_path / "my env", "semilabel")
    assert " " not in plain and not plain.startswith(('"', "'"))
    assert spaced[0] in "\"'" and spaced[-1] == spaced[0] and "my env" in spaced


def test_the_trial_reads_what_its_child_prints():
    """The markers are printed by the child's source and cut off by _read_half: both ends are checked together."""
    for mark in ("SEMILABEL_STEP ", "SEMILABEL_FREE ", "SEMILABEL_TRIAL "):
        assert f'print("{mark}" + ' in gputrial._CHILD
    free = 'SEMILABEL_FREE ' + json.dumps({"free_mb": 9000, "total_mb": 24000})
    out = "\n".join(["SEMILABEL_STEP import", free, "SEMILABEL_STEP load", "SEMILABEL_STEP read",
                     "SEMILABEL_TRIAL " + json.dumps({"device": "cuda", "ok": True, "read_s": 0.02})])
    rep = gputrial._read_half(out, "", False, 300, 41.26)
    assert rep == {"device": "cuda", "ok": True, "read_s": 0.02, "seconds": 41.3}
    cut = gputrial._read_half("\n".join(out.split("\n")[:3]), "RuntimeError: CUDA error\n", False, 300, 3.0)
    assert cut["ok"] is False and cut["stuck_at"] == "load" and cut["free_mb"] == 9000 and "CUDA error" in cut["error"]
    hung = gputrial._read_half("SEMILABEL_STEP import", "", True, 300, 300.0)
    assert hung["hung"] is True and hung["stuck_at"] == "import"


def test_the_trial_child_output_passes_through_run_half(monkeypatch):
    class Done:
        stdout = "SEMILABEL_STEP import\nSEMILABEL_TRIAL " + json.dumps({"device": "cpu", "ok": True}) + "\n"
        stderr = ""
    monkeypatch.setattr(gputrial.subprocess, "run", lambda *a, **k: Done())
    assert gputrial._run_half("cpu", "tiny.pt", False, 5)["ok"] is True


def test_an_upload_differing_only_in_case_does_not_replace_an_image(project):
    import io
    def png(colour):
        buf = io.BytesIO(); Image.new("RGB", (8, 8), colour).save(buf, "PNG"); return buf.getvalue()
    first = project.add_image("Case.png", png("red"))
    before = (project.root / "images" / first).read_bytes()
    second = project.add_image("CASE.png", png("blue"))
    assert second.lower() != first.lower() and second in project.image_names()
    assert (project.root / "images" / first).read_bytes() == before
    with pytest.raises(ValueError):
        project.add_image("case.png", b"not an image")
    assert (project.root / "images" / first).read_bytes() == before      # the failed upload removed only its own file


def test_cancelling_fine_tuning_with_ai_off_is_not_an_error(project):
    server, base = _serve(project)
    try:
        req = urllib.request.Request(base + "/api/finetune/cancel", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", "Origin": base})
        with urllib.request.urlopen(req) as r:
            assert r.status == 200 and json.loads(r.read()) == {"ok": True}
    finally:
        server.shutdown()


def test_an_annotation_file_without_ids_or_areas_can_still_be_saved(project):
    name = project.image_names()[0]
    p = project.ann_path("manual", name)
    ann = json.loads(p.read_text())
    for o in ann["objects"]:
        o.pop("id", None); o.pop("area", None); o.pop("bbox", None)
    p.write_text(json.dumps(ann))
    objs = [{"class_id": o["class_id"], "rle": o["rle"]} for o in ann["objects"]]
    saved = project.save_ann("manual", name, objs, True)
    assert len(saved["objects"]) == len(objs) and all(o["area"] > 0 for o in saved["objects"])


def test_a_fault_inside_the_gpu_trial_does_not_stop_the_start(monkeypatch):
    def broken(*a, **k):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")
    monkeypatch.setattr(gputrial, "_obtain", broken)
    trial = gputrial.obtain({"gpu": {"ok": True}}, ["tiny.pt"])
    assert trial["device"] is None and "ValueError" in trial["reason"] and "without it" in trial["reason"]


def test_the_theme_buttons_do_not_submit_the_dialog():
    js = (Path(__file__).parents[1] / "semilabel" / "static" / "app.js").read_text(encoding="utf-8")
    assert '<button type="button" data-theme-set=' in js and '<button data-theme-set=' not in js


def test_installer_never_deletes_an_environment_that_has_packages(tmp_path, monkeypatch, capsys):
    import subprocess
    import shutil
    ins = _installer()
    venv = tmp_path / ".venv"
    site = venv / ("Lib" if os.name == "nt" else "lib/python3.12") / "site-packages"
    py = ins.venv_python(venv)

    def make(packages):
        shutil.rmtree(venv, ignore_errors=True)
        site.mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("home = x\n")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"")
        for p in packages:
            (site / f"{p}.dist-info").mkdir()

    calls = []
    state = {"pip": False, "ensurepip_works": True, "python_runs": True}

    def quiet(cmd):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        if "ensurepip" in cmd:
            state["pip"] = state["ensurepip_works"]
            return subprocess.CompletedProcess(cmd, 0 if state["ensurepip_works"] else 1, "", "")
        if cmd[-2:] == ["pip", "--version"]:
            return subprocess.CompletedProcess(cmd, 0 if state["pip"] else 1, "", "")
        return subprocess.CompletedProcess(cmd, 0 if state["python_runs"] else 1, "", "")
    monkeypatch.setattr(ins, "quiet", quiet)
    made = []
    monkeypatch.setattr(ins, "run", lambda cmd, what, check=True: made.append(what) or 1)

    # a working environment without pip (as uv makes them): pip is added, nothing is deleted
    make(["torch-2.6.0", "pytest-8.0.0", "pip-24.0"])
    assert ins.venv_packages(venv) == ["pytest", "torch"]
    ins.make_venv(venv, py)
    assert (site / "torch-2.6.0.dist-info").exists() and not made
    assert "has no pip; adding it" in capsys.readouterr().out

    # pip cannot be added and packages are there: stops, names them, deletes nothing
    state.update(pip=False, ensurepip_works=False)
    make(["torch-2.6.0", "numpy-2.1.0"])
    with pytest.raises(SystemExit) as stopped:
        ins.make_venv(venv, py)
    text = str(stopped.value.code)
    assert "numpy, torch" in text and "left as it is" in text and "--venv" in text
    assert (site / "torch-2.6.0.dist-info").exists() and not made

    # nothing installed: made again, and the note gives the real reason
    make([])
    with pytest.raises(SystemExit):  # the stand-in for python -m venv fails here; what matters is that it was tried
        ins.make_venv(venv, py)
    assert made and "nothing installed in it; making it again" in capsys.readouterr().out


def test_fine_tuning_tries_a_step_again_when_the_gpu_runs_out_of_memory():
    from semilabel import finetune as F
    src = (Path(__file__).parents[1] / "semilabel" / "finetune.py").read_text(encoding="utf-8")
    assert F.FinetuneConfig().memory_retries == 3
    trial = (Path(__file__).parents[1] / "semilabel" / "gputrial.py").read_text(encoding="utf-8")
    assert "memory_retries=0" in trial  # the trial must see a run that does not fit
    assert 'gpu_failure(exc) != "oom"' in src and "len(recovered) >= cfg.memory_retries" in src and "ops = max(1, ops // 2)" in src and 'info["memory_retries"]' in src


def test_ctrl_c_ends_the_server_without_python_teardown(project):
    """Ctrl+C: no more requests, fine-tuning told to stop, a save in progress is waited for, then the
    process is ended directly (ending Python the usual way while PyTorch computes in another thread
    aborted on Linux)."""
    from semilabel import server as S
    events = []

    class Srv:
        def server_close(self): events.append("closed")

    class Job:
        def cancel(self): events.append("cancelled")

    class App:
        pass
    app = App(); app.project, app.job = project, Job()
    S.stop(Srv(), app, leave=lambda code: events.append(("left", code)))
    assert events == ["closed", "cancelled", ("left", 0)]
    project.lock.release()                                       # stop() keeps it until the process ends

    held = threading.Event(); go = threading.Event()             # a save in progress in another thread
    def saving():
        with project.lock:
            held.set(); go.wait(5)
    t = threading.Thread(target=saving, daemon=True); t.start(); held.wait(5)
    events.clear()
    threading.Timer(0.3, go.set).start()
    t0 = time.time()
    S.stop(Srv(), app, leave=lambda code: events.append(("left", code)))
    assert time.time() - t0 >= 0.25 and events[-1] == ("left", 0)   # it waited for the save
    project.lock.release()

    class Bad:                                                   # a fault while stopping: it still leaves
        def server_close(self): raise OSError("x")
    events.clear()
    app.job = None
    S.stop(Bad(), app, leave=lambda code: events.append(("left", code)))
    assert events == [("left", 0)]


def test_installer_closing_lines_follow_what_was_installed():
    """Without a demo project the closing lines do not tell the user to start it."""
    import platform, sys
    inst = _installer()
    with_demo = "\n".join(inst.start_lines("semilabel", " --device cpu", True, "/x"))
    assert "demo_project --open --device cpu" in with_demo and "my_project --open --device cpu" in with_demo
    without = "\n".join(inst.start_lines("semilabel", "", False, "/x"))
    assert "demo" not in without and "my_project --open" in without and "127.0.0.1:8765" in without
    assert inst.python_version_of(Path(sys.executable)) == platform.python_version()
    assert inst.python_version_of(Path("no-such-python-here")) == ""
    # --checkpoint none: say what the weights folder holds instead of implying it is empty
    note, tail = inst.checkpoint_lines("none", [], "semilabel-download", "small")
    assert "needs one in the weights folder" in note[0] and tail[0].startswith("A checkpoint (") and "semilabel-download small" in tail[2]
    note, tail = inst.checkpoint_lines("none", ["tiny"], "semilabel-download", "small")
    assert "already holds tiny" in note[0] and "needs one" not in note[0] and tail[0].startswith("Another checkpoint later")
    note, tail = inst.checkpoint_lines("tiny", ["tiny"], "semilabel-download", "small")
    assert note == [] and tail[0].startswith("Another checkpoint later")


def test_a_saved_model_always_has_its_base_checkpoint(tmp_path, monkeypatch):
    """meta.json is in place before decoder.pt: a model stopped between the two is not listed without its base."""
    import torch
    from semilabel import finetune as ft
    from semilabel.store import Project
    project = Project(tmp_path / "p")
    seen = {}
    real = Path.replace

    def spy(self, target):
        if Path(target).name == "decoder.pt":  # the moment the model becomes visible
            seen["meta"] = (Path(target).parent / "meta.json").exists()
            seen["listed_before"] = "m1" in project.model_names()
        return real(self, target)

    monkeypatch.setattr(Path, "replace", spy)
    d = ft.save_decoder(project, "m1", torch.nn.Linear(2, 2), {"base_checkpoint": "sam2.1_hiera_small.pt"})
    assert seen == {"meta": True, "listed_before": False}
    assert project.model_names() == ["m1"] and project.model_base("m1") == "sam2.1_hiera_small.pt"
    assert sorted(p.name for p in d.iterdir()) == ["decoder.pt", "meta.json"]

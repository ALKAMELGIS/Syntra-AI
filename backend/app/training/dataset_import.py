"""Labelled samples made elsewhere, brought into the library as a dataset version.

A folder or a .zip of picture tiles with their boxes, in any of:

  Pascal VOC   one .xml per picture (<object><name> <bndbox>), as LabelImg saves
  YOLO         labels/*.txt next to images/ (class cx cy w h, 0..1), names in
               data.yaml / classes.txt / obj.names
  COCO         one .json with images, annotations (bbox x y w h) and categories

becomes datasets/<class>/vNNN/ in YOLO form (images/{train,val}, labels/{train,val},
data.yaml, manifest.json), split by picture, so Train and the library use it like
a version built from labels. Pictures with no boxes are kept as negatives.
Class names can be renamed on the way (palmtree -> date_palm). Pictures don't
need coordinates: the boxes are in their pixels.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PICTURES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}
MAX_PICTURES = 200_000


class ImportError_(ValueError):
    pass


def _pictures(root: Path) -> dict[str, Path]:
    """stem -> picture path (the first found when a stem repeats)."""
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in PICTURES and p.is_file() and "__MACOSX" not in p.parts:
            out.setdefault(p.stem, p)
            if len(out) > MAX_PICTURES:
                raise ImportError_(f"More than {MAX_PICTURES} pictures")
    return out


def _size(p: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(p) as im:
        return im.size


def read_voc(root: Path, pics: dict[str, Path]) -> dict[str, list]:
    """stem -> [(name, x0, y0, x1, y1) in pixels]"""
    out: dict[str, list] = {}
    for x in sorted(root.rglob("*.xml")):
        try:
            tree = ET.parse(x).getroot()
        except ET.ParseError:
            continue
        if tree.tag != "annotation":
            continue
        fn = (tree.findtext("filename") or "").strip()
        stem = Path(fn).stem if fn and Path(fn).stem in pics else x.stem
        boxes = []
        for o in tree.iter("object"):
            b = o.find("bndbox")
            if b is None:
                continue
            try:
                boxes.append(((o.findtext("name") or "object").strip(),
                              float(b.findtext("xmin")), float(b.findtext("ymin")), float(b.findtext("xmax")), float(b.findtext("ymax"))))
            except (TypeError, ValueError):
                continue
        out[stem] = boxes
    return out


def _yolo_names(root: Path) -> list[str] | None:
    for name in ("data.yaml", "dataset.yaml"):
        for f in root.rglob(name):
            import yaml
            d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            n = d.get("names")
            if isinstance(n, dict):
                return [n[k] for k in sorted(n)]
            if isinstance(n, list):
                return n
    for name in ("classes.txt", "obj.names", "_darknet.labels"):
        for f in root.rglob(name):
            return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return None


def read_yolo(root: Path, pics: dict[str, Path]) -> dict[str, list]:
    names = _yolo_names(root)
    out: dict[str, list] = {}
    for t in sorted(root.rglob("*.txt")):
        if t.name in ("classes.txt", "README.txt") or t.stem not in pics:
            continue
        w, h = _size(pics[t.stem])
        boxes = []
        for ln in t.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) < 5:
                continue
            try:
                c, cx, cy, bw, bh = int(float(v[0])), *map(float, v[1:5])
            except ValueError:
                continue
            name = names[c] if names and 0 <= c < len(names) else str(c)
            boxes.append((name, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        out[t.stem] = boxes
    return out


def read_coco(root: Path, pics: dict[str, Path]) -> dict[str, list]:
    out: dict[str, list] = {}
    for j in sorted(root.rglob("*.json")):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(d, dict) or not {"images", "annotations", "categories"} <= set(d):
            continue
        cats = {c["id"]: c.get("name", str(c["id"])) for c in d["categories"]}
        ims = {i["id"]: Path(i["file_name"]).stem for i in d["images"]}
        for stem in ims.values():
            out.setdefault(stem, [])
        for a in d["annotations"]:
            stem = ims.get(a.get("image_id"))
            if stem is None or not a.get("bbox"):
                continue
            x, y, w, h = a["bbox"]
            out[stem].append((cats.get(a.get("category_id"), "object"), x, y, x + w, y + h))
    return out


def detect_format(root: Path) -> str:
    if any(True for _ in root.rglob("*.xml")):
        for x in root.rglob("*.xml"):
            try:
                if ET.parse(x).getroot().tag == "annotation":
                    return "voc"
            except ET.ParseError:
                continue
    for j in root.rglob("*.json"):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            if isinstance(d, dict) and {"images", "annotations", "categories"} <= set(d):
                return "coco"
        except (ValueError, UnicodeDecodeError):
            continue
    if any(re.fullmatch(r"\d+( [-\d.e]+){4}.*", ln.strip() or "x") for t in list(root.rglob("*.txt"))[:20]
           for ln in t.read_text(encoding="utf-8", errors="replace").splitlines()[:3]):
        return "yolo"
    raise ImportError_("No labels found: expected Pascal VOC .xml, YOLO .txt or a COCO .json")


def import_dataset(root: Path, out: Path, rename: dict[str, str] | None = None, val_split: float = 0.2,
                   keep_negatives: bool = True, seed: int = 0, progress=None) -> dict:
    """Write a YOLO detect dataset at `out` from the samples under `root`. -> manifest"""
    from app.training.dataset_builder import write_data_yaml

    pics = _pictures(root)
    if not pics:
        raise ImportError_("No pictures found (.tif, .jpg, .png)")
    fmt = detect_format(root)
    boxes = {"voc": read_voc, "yolo": read_yolo, "coco": read_coco}[fmt](root, pics)
    rename = {k.strip().lower(): v.strip() for k, v in (rename or {}).items() if k.strip() and v.strip()}
    named = lambda n: rename.get(n.strip().lower(), n.strip())  # noqa: E731
    names = sorted({named(b[0]) for bl in boxes.values() for b in bl})
    if not names:
        raise ImportError_("The labels have no boxes")
    cid = {n: i for i, n in enumerate(names)}
    stems = [s for s in pics if s in boxes and boxes[s]] + ([s for s in pics if not boxes.get(s)] if keep_negatives else [])
    rnd = random.Random(seed)
    rnd.shuffle(stems)
    n_val = max(1, round(len(stems) * val_split)) if len(stems) > 1 else 0
    split = {s: ("val" if i < n_val else "train") for i, s in enumerate(stems)}
    counts = Counter()
    objects = Counter()
    skipped = 0
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(stems):
        src = pics[s]
        w, h = _size(src)
        lines = []
        for name, x0, y0, x1, y1 in boxes.get(s, []):
            x0, x1 = sorted((max(0.0, min(w, x0)), max(0.0, min(w, x1))))
            y0, y1 = sorted((max(0.0, min(h, y0)), max(0.0, min(h, y1))))
            if x1 - x0 < 1 or y1 - y0 < 1:
                skipped += 1
                continue
            lines.append(f"{cid[named(name)]} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
            objects[named(name)] += 1
        sp = split[s]
        shutil.copy2(src, out / "images" / sp / f"{s}{src.suffix.lower()}")
        (out / "labels" / sp / f"{s}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[f"{sp}_images"] += 1
        counts[f"{sp}_objects"] += len(lines)
        if not lines:
            counts[f"{sp}_negatives"] += 1
        if progress and k % 50 == 0:
            progress(round(k / len(stems) * 100, 1))
    write_data_yaml(str(out / "data.yaml"), str(out), names, "detect")
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": names, "task": "detect", "source": "import",
        "format": fmt, "stats": dict(counts), "samples": dict(objects), "split": {"val": val_split, "seed": seed},
        "counts": {sp: {"images": counts[f"{sp}_images"], "objects": counts[f"{sp}_objects"]} for sp in ("train", "val", "test")},
        "skipped_boxes": skipped, "pictures_without_labels_file": sum(1 for s in pics if s not in boxes),
        "gsd_m": None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

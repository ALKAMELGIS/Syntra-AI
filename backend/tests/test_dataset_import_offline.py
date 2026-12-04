"""Labelled samples from elsewhere: Pascal VOC (as in the Date_Tree repo), YOLO and
COCO zips become a YOLO dataset version of their class, renamed on the way;
pictures with no boxes stay as negatives; unsafe zips are refused."""
import io
import json
import time
import zipfile

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import settings
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path / "results")
    settings.ensure_dirs()
    from app.main import app
    return TestClient(app)


def tif(w=256, h=256):
    b = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 90, np.uint8)).save(b, "TIFF")
    return b.getvalue()


VOC = """<annotation><filename>{name}.tif</filename><size><width>256</width><height>256</height><depth>3</depth></size>
{objs}</annotation>"""
OBJ = "<object><name>palmtree</name><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"


def voc_zip(n=10, negatives=2):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for i in range(n):
            z.writestr(f"Date_Tree/train/images/image{i}.tif", tif())
            z.writestr(f"Date_Tree/train/labels/image{i}.xml", VOC.format(name=f"image{i}", objs=OBJ.format(1, 19, 34, 83) + OBJ.format(100, 100, 140, 150)))
        for i in range(n, n + negatives):
            z.writestr(f"Date_Tree/train/images/image{i}.tif", tif())
    return b.getvalue()


def wait(client, job_id):
    for _ in range(100):
        j = client.get(f"/api/training/export-dataset/{job_id}").json()
        if j["status"] in ("completed", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("still running")


def test_voc_like_date_tree_becomes_a_date_palm_dataset(client, tmp_path):
    r = client.post("/api/library/import", files={"file": ("Date_Tree.zip", voc_zip(), "application/zip")},
                    data={"rename": json.dumps({"palmtree": "date_palm"})})
    assert r.status_code == 200, r.text
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "completed", j
    out = tmp_path / "datasets" / "date_palm" / "v001"
    m = json.loads((out / "manifest.json").read_text())
    assert m["format"] == "voc" and m["classes"] == ["date_palm"] and m["samples"] == {"date_palm": 20}
    assert m["stats"]["train_images"] + m["stats"]["val_images"] == 12
    assert m["stats"].get("train_negatives", 0) + m["stats"].get("val_negatives", 0) == 2
    label = next((out / "labels" / "train").glob("image0.txt"), None) or next((out / "labels" / "val").glob("image0.txt"))
    first = label.read_text().splitlines()[0].split()
    assert first[0] == "0" and float(first[1]) == pytest.approx(17.5 / 256, abs=1e-5)
    assert "names:" in (out / "data.yaml").read_text()
    lib = client.get("/api/library").json()
    cls = next(c for c in lib["classes"] if c["slug"] == "date_palm")
    assert cls["datasets"][0]["export_job_id"] == r.json()["job_id"]


def test_yolo_and_coco_are_read_too(client, tmp_path):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("d/images/a.tif", tif())
        z.writestr("d/labels/a.txt", "0 0.5 0.5 0.2 0.2\n")
        z.writestr("d/classes.txt", "car\n")
    j = wait(client, client.post("/api/library/import", files={"file": ("y.zip", b.getvalue())}).json()["job_id"])
    assert j["status"] == "completed" and (tmp_path / "datasets" / "car" / "v001").is_dir()
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("c/pics/p.tif", tif())
        z.writestr("c/ann.json", json.dumps({"images": [{"id": 1, "file_name": "p.tif"}], "categories": [{"id": 3, "name": "ship"}],
                                             "annotations": [{"image_id": 1, "category_id": 3, "bbox": [10, 10, 30, 20]}]}))
    j = wait(client, client.post("/api/library/import", files={"file": ("c.zip", b.getvalue())}).json()["job_id"])
    assert j["status"] == "completed" and (tmp_path / "datasets" / "ship" / "v001").is_dir()


def test_unsafe_or_unlabelled_zips_are_refused(client):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("../../evil.txt", "x")
    assert client.post("/api/library/import", files={"file": ("e.zip", b.getvalue())}).status_code == 400
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("only/pic.tif", tif())
    j = wait(client, client.post("/api/library/import", files={"file": ("n.zip", b.getvalue())}).json()["job_id"])
    assert j["status"] == "error" and "No labels" in j["error"]
    assert client.post("/api/library/import", files={"file": ("x.tar", b"x")}).status_code == 400

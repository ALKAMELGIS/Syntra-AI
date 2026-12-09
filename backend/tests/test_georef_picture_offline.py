"""PNG / JPEG pictures become GeoTIFFs: by world file (+ .prj), by edges, by
control points; a picture with no georeference is refused, never guessed."""
import io
import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from PIL import Image  # noqa: E402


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


def picture(fmt="PNG", w=200, h=100):
    a = np.zeros((h, w, 3), np.uint8)
    a[:, : w // 2] = (200, 30, 30)
    b = io.BytesIO()
    Image.fromarray(a).save(b, fmt)
    return b.getvalue()


def opened(client, info):
    from app.core.image_library import find_entry_by_image_id
    from app.core.config import settings
    e = find_entry_by_image_id(settings.UPLOAD_DIR, info["image_id"])
    return rasterio.open(e["path"])


def test_world_file_and_prj_place_it(client):
    wld = "0.5\n0\n0\n-0.5\n300000.25\n2800000.0\n"      # centre of the top-left pixel
    prj = rasterio.crs.CRS.from_epsg(32640).to_wkt()
    r = client.post("/api/images/picture", files={"file": ("a.png", picture(), "image/png"),
                                                  "world": ("a.pgw", wld.encode()), "prj": ("a.prj", prj.encode())})
    assert r.status_code == 200, r.text
    with opened(client, r.json()) as ds:
        assert ds.crs.to_epsg() == 32640
        assert ds.transform.c == pytest.approx(300000.0) and ds.transform.f == pytest.approx(2800000.25)
        assert ds.count == 3 and ds.width == 200


def test_world_file_without_prj_needs_a_crs(client):
    files = {"file": ("a.png", picture(), "image/png"), "world": ("a.pgw", b"1\n0\n0\n-1\n0\n0\n")}
    assert client.post("/api/images/picture", files=files).status_code == 422
    files = {"file": ("a.png", picture(), "image/png"), "world": ("a.pgw", b"1\n0\n0\n-1\n0\n0\n")}
    assert client.post("/api/images/picture", files=files, data={"crs": "EPSG:32640"}).status_code == 200


def test_edges_stretch_it_over_the_box(client):
    r = client.post("/api/images/picture", files={"file": ("a.jpg", picture("JPEG"), "image/jpeg")},
                    data={"bounds": json.dumps([54.5, 24.4, 54.51, 24.41])})
    assert r.status_code == 200, r.text
    b = r.json()["bounds_wgs84"]
    w, s, e, n = (b["west"], b["south"], b["east"], b["north"]) if isinstance(b, dict) else b
    assert (w, s, e, n) == pytest.approx((54.5, 24.4, 54.51, 24.41), abs=1e-6)


def test_control_points_fit_an_affine(client):
    pts = [{"px": [0, 0], "lonlat": [54.5, 24.41]}, {"px": [200, 0], "lonlat": [54.51, 24.41]},
           {"px": [0, 100], "lonlat": [54.5, 24.4]}, {"px": [200, 100], "lonlat": [54.51, 24.4]}]
    r = client.post("/api/images/picture", files={"file": ("a.png", picture(), "image/png")}, data={"points": json.dumps(pts)})
    assert r.status_code == 200, r.text
    from app.core.image_library import find_entry_by_image_id
    from app.core.config import settings
    e = find_entry_by_image_id(settings.UPLOAD_DIR, r.json()["image_id"])
    assert e["georef"]["how"] == "control points" and e["georef"]["rms_m"] < 50


def test_no_georeference_is_refused_and_nothing_is_kept(client):
    r = client.post("/api/images/picture", files={"file": ("a.png", picture(), "image/png")})
    assert r.status_code == 422 and "georeference" in r.json()["detail"]
    assert client.post("/api/images/picture", files={"file": ("a.gif", b"GIF89a", "image/gif")}).status_code == 400


def test_a_tif_without_a_crs_is_placed_as_a_new_image(client, tmp_path):
    from rasterio.transform import Affine
    raw = tmp_path / "fu.tif"
    with rasterio.open(raw, "w", driver="GTiff", width=120, height=80, count=3, dtype="uint8", transform=Affine.identity()) as f:
        f.write(np.full((3, 80, 120), 90, np.uint8))
    with open(raw, "rb") as fh:
        info = client.post("/api/images", files={"file": ("fu.tif", fh, "image/tiff")}).json()
    r = client.post(f"/api/images/{info['image_id']}/georeference", json={"bounds": [55.3, 25.1, 55.31, 25.11]})
    assert r.status_code == 200, r.text
    new = r.json()
    assert new["image_id"] != info["image_id"] and new["filename"].endswith("-placed.tif")
    with opened(client, new) as ds:
        assert ds.crs.to_epsg() == 3857 and ds.width == 120
    # already placed: refused
    assert client.post(f"/api/images/{new['image_id']}/georeference", json={"bounds": [55.3, 25.1, 55.31, 25.11]}).status_code == 422


def _raw(client, tmp_path):
    from rasterio.transform import Affine
    raw = tmp_path / "pic.tif"
    with rasterio.open(raw, "w", driver="GTiff", width=200, height=100, count=3, dtype="uint8", transform=Affine.identity()) as f:
        f.write(np.full((3, 100, 200), 120, np.uint8))
    with open(raw, "rb") as fh:
        return client.post("/api/images", files={"file": ("pic.tif", fh, "image/tiff")}).json()


def test_fit_then_save_with_control_points_and_with_corners(client, tmp_path):
    info = _raw(client, tmp_path)
    pts = [{"px": [0, 0], "lonlat": [56.36, 25.161]}, {"px": [200, 0], "lonlat": [56.362, 25.161]},
           {"px": [200, 100], "lonlat": [56.362, 25.16]}, {"px": [0, 100], "lonlat": [56.36, 25.16]}]
    fit = client.post(f"/api/images/{info['image_id']}/georef/fit", json={"points": pts, "transform": "affine"}).json()
    assert fit["rms_m"] < 1 and len(fit["corners"]) == 4
    r = client.post(f"/api/images/{info['image_id']}/georeference", json={"points": pts, "transform": "projective"})
    assert r.status_code == 200, r.text
    r = client.post(f"/api/images/{info['image_id']}/georeference", json={"corners": [p["lonlat"] for p in pts]})
    assert r.status_code == 200, r.text
    with opened(client, r.json()) as ds:
        assert ds.crs.to_epsg() == 3857 and ds.count == 4


def test_auto_needs_a_reference_image_there(client, tmp_path):
    info = _raw(client, tmp_path)
    r = client.post(f"/api/images/{info['image_id']}/georef/auto", json={"corners": [[56.36, 25.161], [56.362, 25.161], [56.362, 25.16], [56.36, 25.16]]})
    assert r.status_code == 422 and "library" in r.json()["detail"]

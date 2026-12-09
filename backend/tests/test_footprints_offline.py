"""Open building footprints: the sources read offline from fakes, a Run over a box or an
image, and footprints made into samples (align, snap, clean, training areas)."""
import gzip
import json

import numpy as np
import pytest

from app.engine import footprints as fp

# --------------------------------------------------------------- sources


def test_quadkeys_cover_the_box():
    assert fp.quadkeys([10, 10, 11, 11], z=1) == ["1"]
    assert fp.quadkeys([-10, -10, -9, -9], z=1) == ["2"]
    assert sorted(fp.quadkeys([-1, -1, 1, 1], z=1)) == ["0", "1", "2", "3"]
    assert all(len(q) == 9 for q in fp.quadkeys([54.3, 24.4, 54.4, 24.5]))


def test_refuses_a_box_too_big_or_reversed():
    with pytest.raises(fp.FootprintError, match="km²"):
        fp.check_bbox([54.0, 24.0, 54.5, 24.5])
    with pytest.raises(fp.FootprintError):
        fp.check_bbox([54.4, 24.4, 54.3, 24.5])


def _ms_fake(bbox, inside=3, outside=2):
    w, s, e, n = bbox
    q = fp.quadkeys(bbox)[0]
    lines = []
    for i in range(inside + outside):
        x = w + (e - w) * (0.2 + 0.1 * i) if i < inside else e + 0.5 + i * 0.01
        y = s + (n - s) * 0.5
        ring = [[x, y], [x + 1e-4, y], [x + 1e-4, y + 1e-4], [x, y + 1e-4], [x, y]]
        lines.append(json.dumps({"type": "Feature", "properties": {"height": 7.5 if i == 0 else -1, "confidence": 0.9 if i else -1},
                                 "geometry": {"type": "Polygon", "coordinates": [ring]}}))
    files = {
        fp.MS_LINKS: f"Location,QuadKey,Url,Size,UploadDate\nUAE,{q},https://x/ae.csv.gz,1MB,2023\nOther,0,https://x/o.csv.gz,1MB,2023\n".encode(),
        "https://x/ae.csv.gz": gzip.compress("\n".join(lines).encode()),
    }
    calls = []

    def get(url, timeout=120, data=None):
        calls.append(url)
        return files[url]
    return get, calls


def test_microsoft_keeps_the_buildings_in_the_box_and_caches(tmp_path):
    bbox = [54.36, 24.45, 54.38, 24.47]
    get, calls = _ms_fake(bbox)
    feats = fp.fetch("microsoft", bbox, tmp_path, get=get)
    assert len(feats) == 3
    assert feats[0]["properties"]["height_m"] == 7.5 and "score" not in feats[0]["properties"]
    assert feats[1]["properties"]["score"] == 0.9 and feats[1]["properties"]["class_name"] == "building"
    n = len(calls)
    assert len(fp.fetch("microsoft", bbox, tmp_path, get=get)) == 3
    assert len(calls) == n                                  # second time from the cache


def test_osm_ways_and_multipolygons(tmp_path):
    def get(url, timeout=120, data=None):
        assert b"building" in data
        g = [{"lat": 24.45, "lon": 54.36}, {"lat": 24.45, "lon": 54.361}, {"lat": 24.451, "lon": 54.361}, {"lat": 24.451, "lon": 54.36}]
        return json.dumps({"elements": [
            {"type": "way", "id": 1, "tags": {"building": "house", "building:levels": "2"}, "geometry": g},
            {"type": "relation", "id": 2, "tags": {"building": "yes"},
             "members": [{"role": "outer", "geometry": g}, {"role": "inner", "geometry": g}]},
        ]}).encode()
    feats = fp.fetch("osm", [54.35, 24.44, 54.37, 24.46], tmp_path, get=get)
    assert len(feats) == 2
    assert feats[0]["properties"]["levels"] == 2 and feats[0]["properties"]["osm_id"] == "way/1"
    ring = feats[0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_a_run_over_a_drawn_area_lands_like_a_result(client, monkeypatch):
    bbox = [54.36, 24.45, 54.38, 24.47]
    get, _ = _ms_fake(bbox)
    monkeypatch.setitem(fp.FETCH, "microsoft", lambda b, c, get_=None, **k: fp.fetch_microsoft(b, c, get=get))
    r = client.post("/api/predict", json={"model_id": "footprints_microsoft", "bbox": bbox})
    assert r.status_code == 200, r.text
    job = client.get(f"/api/predict/{r.json()['job_id']}").json()
    assert job["status"] == "completed", job
    assert job["has_aoi"] and job["area_km2"] > 0 and job["result"]["final_detection_count"] == 3
    gj = client.get(f"/api/results/{job['job_id']}/footprints_microsoft").json()
    assert gj["licence"] == "CDLA-Permissive-2.0"
    assert all(f["properties"]["area_m2"] > 0 for f in gj["features"])


def test_a_run_needs_an_area_or_an_image(client):
    assert client.post("/api/predict", json={"model_id": "footprints_osm"}).status_code == 400
    r = client.post("/api/predict", json={"model_id": "footprints_osm", "bbox": [50, 20, 51, 21]})
    assert r.status_code == 400 and "km²" in r.json()["detail"]


def test_sources_say_what_overture_needs(client):
    s = {x["id"]: x for x in client.get("/api/footprints/sources").json()["sources"]}
    assert s["microsoft"]["available"] and s["microsoft"]["licence"] == "CDLA-Permissive-2.0"
    assert s["overture"]["available"] or s["overture"]["needs"]


# --------------------------------------------------------------- samples
rasterio = pytest.importorskip("rasterio")
pytest.importorskip("cv2")
pytest.importorskip("shapely")

# buildings on the image (pixels, x0 y0 x1 y1); the footprints come 12 px east and 8 px north of them
HOUSES = [(100, 100, 180, 160), (300, 120, 380, 200), (120, 400, 220, 470), (600, 600, 700, 690), (650, 150, 720, 230)]
SHIFT = (12, -8)


@pytest.fixture()
def site(tmp_path, monkeypatch, client):
    from rasterio.transform import from_origin

    from app.core.config import settings
    from app.engine import click_segment

    click_segment.set_engine(None)
    monkeypatch.setattr(click_segment, "status", lambda: {"ready": False})
    rng = np.random.default_rng(5)
    img = (90 + rng.integers(0, 10, (3, 800, 900))).astype(np.uint8)
    for x0, y0, x1, y1 in HOUSES:
        img[:, y0:y1, x0:x1] = 230
    p = tmp_path / "site.tif"
    with rasterio.open(p, "w", driver="GTiff", width=900, height=800, count=3, dtype="uint8",
                       crs="EPSG:32640", transform=from_origin(300000, 2800000, 0.3, 0.3)) as f:
        f.write(img)
    settings.ensure_dirs()
    with open(p, "rb") as fh:
        info = client.post("/api/images", files={"file": ("site.tif", fh, "image/tiff")}).json()
    return client, info


def _ll(img, x, y):
    from app.annotations import store
    return list(store.pixel_to_lonlat(x, y, img["bounds_wgs84"], img["width"], img["height"]))


def _footprints(img, boxes):
    out = []
    for x0, y0, x1, y1 in boxes:
        x0, x1, y0, y1 = x0 + SHIFT[0], x1 + SHIFT[0], y0 + SHIFT[1], y1 + SHIFT[1]
        ring = [_ll(img, x, y) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
        out.append({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return out


def test_align_finds_the_shift():
    from app.training.footprint_samples import estimate_shift
    g = np.zeros((300, 300), np.float32)
    g[50, 40:120] = g[110, 40:120] = 1
    g[50:111, 40] = g[50:111, 120] = 1
    ring = [[45, 47], [125, 47], [125, 107], [45, 107]]
    dx, dy, sure = estimate_shift(g, [ring], 10)
    assert (dx, dy) == (-5, 3) and sure > 1.03


def test_train_cells_leave_out_unsure_ones():
    from app.training.footprint_samples import train_cells
    rings = [[[10, 10], [30, 10], [30, 30], [10, 30]], [[110, 10], [130, 10], [130, 30], [110, 30]],
             [[150, 10], [170, 10], [170, 30], [150, 30]]]
    cells = train_cells(rings, ["sample", "sample", "unsure"], 400, 100, 100)
    assert cells == [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]


def test_samples_without_sam_are_aligned_and_written_as_labels(site, monkeypatch):
    c, img = site
    monkeypatch.setitem(fp.FETCH, "microsoft", lambda b, cache, **k: _footprints(img, HOUSES))
    c.post(f"/api/images/{img['image_id']}/annotations",
           json={"class_name": "car", "points_lonlat": [_ll(img, 5, 5), _ll(img, 20, 5), _ll(img, 20, 20)]})
    for _ in range(2):                                        # a rerun replaces, never doubles
        r = c.post("/api/footprints/samples", json={"image_id": img["image_id"], "source": "microsoft"})
        assert r.status_code == 200, r.text
        job = c.get(f"/api/footprints/samples/{r.json()['job_id']}").json()
        assert job["status"] == "completed", job
    res = job["result"]
    assert res["samples"] == 5 and not res["snapped"] and res["licence"] == "CDLA-Permissive-2.0"
    assert 2.5 < res["shift_m"] < 5 and res["shift_dir"] == "SW"     # back 12 px west, 8 px south
    anns = c.get(f"/api/images/{img['image_id']}/annotations").json()["annotations"]
    houses = [a for a in anns if a["class_name"] == "building"]
    assert len(houses) == 5 and sum(a["class_name"] == "car" for a in anns) == 1
    x0 = min(p[0] for p in houses[0]["points_px"])
    y0 = min(p[1] for p in houses[0]["points_px"])
    assert abs(x0 - 100) <= 2 and abs(y0 - 100) <= 2
    assert any(a["class_name"] == "__train_area__" for a in anns)


def test_snap_keeps_drops_and_flags(site, monkeypatch):
    from app.engine import click_segment

    class RoofEngine:                     # SAM stand-in: the bright pixels inside the box
        def encode(self, rgb):
            return {"rgb": rgb}

        def decode(self, emb, points, labels):
            rgb = emb["rgb"]
            m = np.zeros(rgb.shape[:2], bool)
            (x0, y0), (x1, y1) = points[:2]
            sl = (slice(max(0, int(y0)), int(y1)), slice(max(0, int(x0)), int(x1)))
            m[sl] = rgb[sl][..., 0] > 180
            return m, 0.9

    click_segment.set_engine(RoofEngine())
    monkeypatch.setattr(click_segment, "status", lambda: {"ready": True})
    c, img = site
    # one footprint where nothing stands, one twice the house
    boxes = HOUSES[:4] + [(400, 650, 470, 720), (650, 150, 770, 280)]
    monkeypatch.setitem(fp.FETCH, "microsoft", lambda b, cache, **k: _footprints(img, boxes))
    r = c.post("/api/footprints/samples", json={"image_id": img["image_id"], "source": "microsoft"})
    res = c.get(f"/api/footprints/samples/{r.json()['job_id']}").json()["result"]
    assert res["snapped"]
    assert (res["samples"], res["dropped"], res["unsure"]) == (4, 1, 1), res
    st = sorted(f["properties"]["status"] for f in res["preview"]["features"])
    assert st == ["dropped", "unsure"]
    click_segment.set_engine(None)


def test_samples_refuse_an_unknown_image(client):
    assert client.post("/api/footprints/samples", json={"image_id": "nope"}).status_code == 404


def test_osm_moves_to_the_next_server_when_one_is_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "OVERPASS", ["https://busy/api", "https://broken/api", "https://ok/api"])
    monkeypatch.setattr(fp.time, "sleep", lambda s: None)
    calls = []

    def get(url, timeout=120, data=None):
        calls.append(url)
        if "busy" in url:
            raise fp.FootprintError("502")
        if "broken" in url:
            return json.dumps({"elements": [], "remark": "runtime error: open64: 2 No such file"}).encode()
        return json.dumps({"elements": []}).encode()
    assert fp.fetch("osm", [54.35, 24.44, 54.37, 24.46], tmp_path, get=get) == []
    assert calls == ["https://busy/api", "https://busy/api", "https://broken/api", "https://ok/api"]
    monkeypatch.setattr(fp, "OVERPASS", ["https://busy/api"])
    with pytest.raises(fp.FootprintError, match="busy"):
        fp.fetch("osm", [54.35, 24.44, 54.37, 24.46], tmp_path, get=get)


def test_overture_release_from_the_catalog(monkeypatch):
    monkeypatch.delenv("SYNTRA_OVERTURE_RELEASE", raising=False)
    links = [{"rel": "child", "href": "https://stac.overturemaps.org/2026-10-21.0/catalog.json"},
             {"rel": "child", "href": "https://stac.overturemaps.org/2026-11-18.0/catalog.json"}]
    assert fp.overture_release(lambda u, timeout=30: json.dumps({"latest": "2026-11-18.0"}).encode()) == "2026-11-18.0"
    assert fp.overture_release(lambda u, timeout=30: json.dumps({"links": links}).encode()) == "2026-11-18.0"


def test_microsoft_coverage_from_its_tile_list(tmp_path):
    bbox = [54.36, 24.45, 54.38, 24.47]
    get, _ = _ms_fake(bbox)
    assert fp.microsoft_covers(bbox, tmp_path, get=get) is True
    assert fp.microsoft_covers([-175.35, -21.1, -175.34, -21.09], tmp_path, get=get) is False


def test_out_of_memory_is_said_plainly():
    from app.api.predict import plain_error
    msg = plain_error(RuntimeError("Unable to allocate 8.47 MiB for an array with shape (1490, 1490)"))
    assert "ran out of memory" in msg and "MiB" not in msg
    assert plain_error(ValueError("other")) == "other"


def test_deleting_an_image_keeps_its_labels(site):
    """A picture deleted from the library: its labels (training samples) stay in the class library."""
    c, img = site
    c.post(f"/api/images/{img['image_id']}/annotations",
           json={"class_name": "car", "points_lonlat": [_ll(img, 5, 5), _ll(img, 20, 5), _ll(img, 20, 20)]})
    entry = next(e for e in c.get("/api/images").json() if e.get("image_id") == img["image_id"])
    assert entry["labels"] == 1
    from app.annotations import store
    folder = entry["path"].replace("\\", "/").split("/")[-2]
    assert c.delete(f"/api/images/library/{folder}").status_code == 200
    assert all(e.get("image_id") != img["image_id"] for e in c.get("/api/images").json())
    assert len(store.load_annotations(entry["path"])) == 1


def test_overture_reads_only_the_files_that_touch_the_box(tmp_path):
    base = "https://stac.overturemaps.org/2026-11-18.0/buildings/building/"
    items = {f"{base}0000{i}/0000{i}.json": {"bbox": bb, "assets": {"aws": {"href": f"https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/release/2026-11-18.0/theme=buildings/type=building/part-{i}.parquet"}}}
             for i, bb in enumerate([[-180, -85, -86, 14], [50, 20, 60, 30], [54.0, 24.0, 54.5, 24.6]])}
    calls = []

    def get(url, timeout=120, data=None):
        calls.append(url)
        if url.endswith("collection.json"):
            return json.dumps({"links": [{"rel": "item", "href": u.replace(base, "./")} for u in items]}).encode()
        return json.dumps(items[url]).encode()
    files = fp.overture_files("2026-11-18.0", [54.36, 24.45, 54.38, 24.47], tmp_path, get)
    assert files == ["s3://overturemaps-us-west-2/release/2026-11-18.0/theme=buildings/type=building/part-1.parquet",
                     "s3://overturemaps-us-west-2/release/2026-11-18.0/theme=buildings/type=building/part-2.parquet"]
    n = len(calls)
    assert fp.overture_files("2026-11-18.0", [-175.35, -21.1, -175.34, -21.09], tmp_path, get)[0].endswith("part-0.parquet")
    assert len(calls) == n                                   # the index is kept per release

"""Export to GeoTIFF: a drawn area cut out of one of your images, as a new library image."""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture()
def img(tmp_path, client):
    from rasterio.transform import from_origin

    from app.core.config import settings
    a = np.zeros((3, 400, 500), np.uint8)
    a[0] = np.arange(500, dtype=np.uint16)[None, :] % 256
    p = tmp_path / "drone.tif"
    with rasterio.open(p, "w", driver="GTiff", width=500, height=400, count=3, dtype="uint8",
                       crs="EPSG:32640", transform=from_origin(300000, 2800000, 0.1, 0.1)) as f:
        f.write(a)
    settings.ensure_dirs()
    with open(p, "rb") as fh:
        return client.post("/api/images", files={"file": ("drone.tif", fh, "image/tiff")}).json()


def _ll(x, y):
    from pyproj import Transformer
    return list(Transformer.from_crs("EPSG:32640", "EPSG:4326", always_xy=True).transform(x, y))


def test_the_area_comes_out_with_its_own_pixels_and_a_mask(client, img):
    # a triangle over x 300010..300030, y 2799970..2799990 (pixels 100..300, 100..300)
    tri = {"type": "Polygon", "coordinates": [[_ll(300010, 2799990), _ll(300030, 2799990), _ll(300010, 2799970), _ll(300010, 2799990)]]}
    r = client.post(f"/api/images/{img['image_id']}/clip", json={"geometry": tri})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["source"] == f"clip:{img['image_id']}" and out["filename"].startswith("drone-area")
    with rasterio.open(out["path"]) as ds:
        assert ds.crs.to_epsg() == 32640 and abs(ds.res[0] - 0.1) < 1e-9
        assert 195 <= ds.width <= 205 and 195 <= ds.height <= 205
        band = ds.read(1)
        x0 = round((ds.transform.c - 300000) / 0.1)
        assert band[5, 5] == (x0 + 5) % 256                         # the same pixels, no resampling
        m = ds.dataset_mask()
        assert m[5, 5] == 255 and m[-5, -5] == 0                     # outside the triangle: masked
    d = client.get(f"/api/images/{out['image_id']}/download")
    assert d.status_code == 200 and d.content[:2] in (b"II", b"MM")


def test_an_area_off_the_image_is_refused(client, img):
    far = {"type": "Polygon", "coordinates": [[[10, 10], [10.01, 10], [10.01, 10.01], [10, 10]]]}
    r = client.post(f"/api/images/{img['image_id']}/clip", json={"geometry": far})
    assert r.status_code == 422 and "off this image" in r.json()["detail"]
    assert client.post("/api/images/nope/clip", json={"geometry": far}).status_code == 404


def test_a_rotated_image_footprint_is_not_its_box(tmp_path):
    """Only the image's own pixels: a diamond inside its square keeps the middle, not the corners."""
    from rasterio.transform import from_origin

    from app.engine.clip import valid_footprint_wgs84
    yy, xx = np.mgrid[0:200, 0:200]
    diamond = (abs(xx - 100) + abs(yy - 100)) <= 100
    p = tmp_path / "rot.tif"
    with rasterio.open(p, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint8", nodata=0,
                       crs="EPSG:32640", transform=from_origin(300000, 2800000, 1, 1)) as f:
        f.write((diamond * 200).astype(np.uint8), 1)
    fp = valid_footprint_wgs84(str(p))
    from shapely.geometry import Point
    mid, corner = _ll(300100, 2799900), _ll(300005, 2799995)
    assert fp.contains(Point(*mid)) and not fp.contains(Point(*corner))

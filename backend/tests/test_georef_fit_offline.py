"""Control-point georeferencing: each transformation recovers a known placement,
residuals and RMS are in metres, the saved GeoTIFF is north-up where the points
say, and auto points are found against a georeferenced reference image."""
import math

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
cv2 = pytest.importorskip("cv2")

from app.engine import georef_fit as gf  # noqa: E402
from app.engine.georef_image import GeorefError, merc  # noqa: E402


def lonlat(x, y):
    return list(gf.unmerc(x, y))


def placed_points(width=1000, height=600, angle=12, gsd=0.5, at=(56.36, 25.16), n=6):
    """Points of a picture laid at `at`, turned `angle` degrees, `gsd` m a pixel."""
    ox, oy = merc(*at)
    a = math.radians(angle)
    rng = np.random.default_rng(0)
    pts = []
    for c, r in rng.uniform([0, 0], [width, height], (n, 2)):
        x = ox + gsd * (c * math.cos(a) + r * math.sin(a))
        y = oy + gsd * (c * math.sin(a) - r * math.cos(a))
        pts.append({"px": [float(c), float(r)], "lonlat": lonlat(x, y)})
    return pts


@pytest.mark.parametrize("kind", ["similarity", "affine", "projective", "poly2"])
def test_each_transformation_fits_a_turned_picture_exactly(kind):
    ev = gf.evaluate(placed_points(), kind, 1000, 600)
    assert ev["rms_m"] < 0.05 and len(ev["residuals_m"]) == 6


def test_a_misplaced_point_shows_in_its_residual():
    pts = placed_points()
    pts[2]["lonlat"][0] += 2e-5                                # about 2 m east
    ev = gf.evaluate(pts, "affine", 1000, 600)
    assert ev["residuals_m"][2] == max(ev["residuals_m"]) and ev["rms_m"] > 0.3


def test_too_few_points_or_a_line_are_refused():
    with pytest.raises(GeorefError):
        gf.evaluate(placed_points(n=2), "affine", 1000, 600)
    line = [{"px": [i * 10.0, i * 10.0], "lonlat": [56 + i * 1e-4, 25 + i * 1e-4]} for i in range(4)]
    with pytest.raises(GeorefError):
        gf.evaluate(line, "affine", 1000, 600)


def test_warp_writes_a_north_up_geotiff_where_the_points_say(tmp_path):
    src = tmp_path / "pic.tif"
    img = np.zeros((3, 600, 1000), np.uint8)
    img[:, 280:320, 480:520] = 255                              # a white square at (500, 300)
    with rasterio.open(src, "w", driver="GTiff", width=1000, height=600, count=3, dtype="uint8") as f:
        f.write(img)
    pts = placed_points(angle=30)
    out = tmp_path / "out.tif"
    info = gf.warp(src, out, pts, "affine")
    assert info["gsd_m"] == pytest.approx(0.5, rel=0.02)
    # where the square's centre should land
    ox, oy = merc(56.36, 25.16)
    a = math.radians(30)
    x = ox + 0.5 * (500 * math.cos(a) + 300 * math.sin(a))
    y = oy + 0.5 * (500 * math.sin(a) - 300 * math.cos(a))
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 3857 and ds.count == 4 and ds.transform.b == 0
        r, c = ds.index(x, y)
        assert ds.read(1)[r, c] == 255 and ds.read(4)[r, c] == 255
        assert ds.read(4)[0, 0] == 0                            # outside the turned picture: transparent


def test_auto_points_match_a_reference(tmp_path):
    rng = np.random.default_rng(5)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (900, 1300)).astype(np.uint8), (0, 0), 2)
    for _ in range(80):                                         # corners and edges for ORB
        x, y = rng.integers(20, 1250), rng.integers(20, 850)
        cv2.rectangle(scene, (int(x), int(y)), (int(x + rng.integers(10, 40)), int(y + rng.integers(10, 40))), int(rng.integers(0, 255)), -1)
    ox, oy = merc(56.36, 25.16)
    ref = tmp_path / "ref.tif"
    with rasterio.open(ref, "w", driver="GTiff", width=1300, height=900, count=3, dtype="uint8", crs="EPSG:3857",
                       transform=rasterio.transform.from_origin(ox, oy, 0.5, 0.5)) as f:
        f.write(np.repeat(scene[None], 3, axis=0))
    pic = tmp_path / "pic.tif"
    crop = scene[150:750, 200:1100]                             # the picture: a part of the scene
    with rasterio.open(pic, "w", driver="GTiff", width=900, height=600, count=3, dtype="uint8") as f:
        f.write(np.repeat(crop[None], 3, axis=0))
    rough = [lonlat(ox + 200 * 0.5 + 15, oy - 150 * 0.5), lonlat(ox + 1100 * 0.5 + 15, oy - 150 * 0.5),
             lonlat(ox + 1100 * 0.5 + 15, oy - 750 * 0.5), lonlat(ox + 200 * 0.5 + 15, oy - 750 * 0.5)]
    pts = gf.auto_points(pic, ref, rough)
    assert len(pts) >= 8
    ev = gf.evaluate(pts, "affine", 900, 600)
    assert ev["rms_m"] < 1.0
    top_left = ev["corners"][0]
    want = lonlat(ox + 100, oy - 75)
    assert abs(top_left[0] - want[0]) < 1e-5 and abs(top_left[1] - want[1]) < 1e-5

"""A basemap area as a GeoTIFF: stitched and georeferenced right, and only from
sources whose terms allow keeping tiles, on public hosts."""
import io

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from PIL import Image  # noqa: E402


def _tile(_url):
    b = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 120, np.uint8)).save(b, "PNG")
    return b.getvalue()


def test_capture_writes_a_web_mercator_geotiff_over_the_box(tmp_path):
    from rasterio.warp import transform_bounds

    from app.engine import basemap_capture as bc

    box = (55.27, 25.19, 55.28, 25.20)                    # about 1 km, Dubai
    p = bc.plan(box, 17)
    assert 4 <= p["tiles"] <= 40 and 0.9 < p["gsd_m"] < 1.2
    out = tmp_path / "a.tif"
    info = bc.capture("https://tiles.example/{z}/{x}/{y}.png", box, 17, out, fetch=_tile)
    assert info["missing"] == 0
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 3857 and ds.count == 3
        w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        assert abs(w - box[0]) < 2e-5 and abs(e - box[2]) < 2e-5 and abs(s - box[1]) < 2e-5 and abs(n - box[3]) < 2e-5
        assert (ds.width, ds.height) == (p["width"], p["height"])


def test_too_many_tiles_and_bad_boxes_are_refused(tmp_path):
    from app.engine import basemap_capture as bc

    with pytest.raises(bc.CaptureError, match="tiles"):
        bc.capture("https://t.example/{z}/{x}/{y}", (55.0, 25.0, 55.5, 25.5), 19, tmp_path / "x.tif", fetch=_tile)
    with pytest.raises(bc.CaptureError):
        bc.plan((55.3, 25.2, 55.2, 25.3), 17)


def test_providers_whose_terms_forbid_it_and_private_hosts_are_refused(monkeypatch):
    from app.engine import basemap_capture as bc

    for url in ("https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                "https://ecn.t0.tiles.virtualearth.net/tiles/a{q}.jpeg?{z}{x}{y}"):
        with pytest.raises(bc.CaptureError, match="terms"):
            bc.check_url(url)
    monkeypatch.setattr(bc.socket, "getaddrinfo", lambda h, p: [(0, 0, 0, "", ("127.0.0.1", 0))])
    with pytest.raises(bc.CaptureError, match="public"):
        bc.check_url("https://tiles.example/{z}/{x}/{y}.png")
    monkeypatch.setattr(bc.socket, "getaddrinfo", lambda h, p: [(0, 0, 0, "", ("93.184.216.34", 0))])
    assert bc.check_url("https://tiles.example/{z}/{x}/{y}.png")
    with pytest.raises(bc.CaptureError, match=r"\{z\}"):
        bc.check_url("https://tiles.example/tile.png")


def test_api_adds_the_area_to_the_library(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import settings
    from app.engine import basemap_capture as bc

    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "images")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.delenv("SYNTRA_AUTH", raising=False)
    real = bc.capture
    monkeypatch.setattr(bc, "capture", lambda t, b, z, out: real(t, b, z, out, fetch=_tile))
    from app.main import app

    c = TestClient(app)
    assert c.get("/api/images/basemap-sources").json()["sources"][0]["id"] == "usgs"
    r = c.post("/api/images/from-basemap", json={"source": "usgs", "bbox": [-77.04, 38.89, -77.03, 38.90], "zoom": 16, "name": "dc"})
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["filename"].startswith("dc-z16-") and e["source"] == "basemap:usgs" and e["bounds_wgs84"]
    assert c.post("/api/images/from-basemap", json={"source": "usgs", "bbox": [-77.04, 38.89, -77.03, 38.90], "zoom": 19}).status_code == 422
    assert c.post("/api/images/from-basemap", json={"source": "custom", "url": "https://mt0.google.com/vt?x={x}&y={y}&z={z}",
                                                    "bbox": [-77.04, 38.89, -77.03, 38.90], "zoom": 16}).status_code == 422


def test_an_arcgis_mapserver_address_becomes_its_tile_url():
    from app.engine.basemap_capture import arcgis_template
    base = "https://maps.example.ae/agsimage/rest/services/Sat/AD_2026_WM/MapServer"
    want = base + "/tile/{z}/{y}/{x}"
    assert arcgis_template(base + "?f=jsapi") == want
    assert arcgis_template(base + "/") == want
    assert arcgis_template(base + "/tile") == want
    assert arcgis_template(want) == want
    assert arcgis_template("https://tiles.example.com/a.png") == "https://tiles.example.com/a.png"


def test_auto_zoom_takes_the_finest_that_fits_and_steps_down_when_the_service_has_none(tmp_path):
    import io

    from PIL import Image

    from app.engine import basemap_capture as bc

    box = (54.57, 24.42, 54.575, 24.425)                       # about 500 m
    z = bc.best_zoom(box, 22)
    assert bc.plan(box, z)["tiles"] <= bc.MAX_TILES and (z == 22 or bc.plan(box, z + 1)["tiles"] > bc.MAX_TILES)
    tile = io.BytesIO()
    Image.new("RGB", (256, 256), (40, 120, 40)).save(tile, "PNG")

    def fetch(url):                                             # this service's cache stops at zoom 18
        z = int(url.split("/")[-3])
        if z > 18:
            raise OSError("404")
        return tile.getvalue()
    info = bc.capture_auto("https://t.example/{z}/{y}/{x}", box, 20, tmp_path / "a.tif", fetch)
    assert info["zoom"] == 18 and info["missing"] == 0


def test_a_service_that_does_not_answer_fails_fast_with_a_clear_reason(tmp_path):
    from app.engine import basemap_capture as bc

    calls = []

    def fetch(url):
        calls.append(url)
        raise OSError("connect timeout")
    with pytest.raises(bc.CaptureError, match="didn't answer"):
        bc.capture_auto("https://sdi.example/{z}/{y}/{x}", (54.57, 24.42, 54.575, 24.425), 20, tmp_path / "a.tif", fetch)
    assert len(calls) <= 4                                      # the probe tiles only, not the whole area


def test_the_service_token_goes_only_to_its_own_host(monkeypatch):
    from app.engine import basemap_capture as bc
    monkeypatch.setenv("SYNTRA_IMAGERY_URL", "https://sdi.example.ae/rest/services/Sat/X/MapServer")
    monkeypatch.setenv("SYNTRA_IMAGERY_TOKEN", "abc")
    assert bc._url("https://sdi.example.ae/rest/services/Sat/X/MapServer/tile/{z}/{y}/{x}", 3, 1, 2).endswith("/tile/3/2/1?token=abc")
    assert "token" not in bc._url("https://other.example.com/{z}/{x}/{y}.png", 3, 1, 2)

"""A plain picture (PNG or JPEG) made into a GeoTIFF the library can use.

Where it sits on the earth comes from, in this order:

1. its world file (.pgw / .pngw / .jgw / .jpgw / .wld, as GIS programs save next
   to an image), with the CRS from a .prj next to it, else the one the user chose;
2. a GDAL .aux.xml next to it;
3. the area the user gives: the image's edges as [west, south, east, north] in
   lon/lat, stretched over that box in Web Mercator (EPSG:3857);
4. control points: three or more pairs of an image pixel and its lon/lat, fitted
   with a least-squares affine (in EPSG:3857), when the picture isn't north-up or
   its edges aren't known exactly.

The output is an RGB GeoTIFF (deflate, 256 px tiles), so it enters the library
like an upload. Nothing is guessed: with none of these the image is refused.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PICTURE_EXT = (".png", ".jpg", ".jpeg")
WORLD_EXT = (".pgw", ".pngw", ".jgw", ".jpgw", ".wld", ".tfw")
R = 6378137.0
MAX_PIXELS = 400_000_000          # 20000 x 20000


class GeorefError(ValueError):
    pass


def merc(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, 85.0511), -85.0511)
    return math.radians(lon) * R, math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R


def read_world_file(text: str):
    """Six lines A D B E C F -> an Affine for the top-left corner of the top-left pixel."""
    from affine import Affine

    try:
        a, d, b, e, c, f = (float(x) for x in text.split()[:6])
    except ValueError:
        raise GeorefError("The world file needs six numbers, one a line")
    # a world file gives the centre of the top-left pixel
    return Affine(a, b, c - a / 2 - b / 2, d, e, f - d / 2 - e / 2)


def fit_control_points(points: list[dict]):
    """[{"px": [col, row], "lonlat": [lon, lat]}, ...] (3+) -> (Affine in EPSG:3857, rms metres)."""
    from affine import Affine

    if len(points) < 3:
        raise GeorefError("Place at least three control points")
    src = np.array([[p["px"][0], p["px"][1], 1.0] for p in points])
    dst = np.array([merc(*p["lonlat"]) for p in points])
    if np.linalg.matrix_rank(src) < 3:
        raise GeorefError("The control points are on one line: spread them over the image")
    cx, *_ = np.linalg.lstsq(src, dst[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(src, dst[:, 1], rcond=None)
    rms = float(np.sqrt(np.mean((src @ cx - dst[:, 0]) ** 2 + (src @ cy - dst[:, 1]) ** 2)))
    return Affine(cx[0], cx[1], cx[2], cy[0], cy[1], cy[2]), rms


def make_geotiff(picture: Path, out: Path, *, world: str | None = None, prj: str | None = None,
                 aux_xml: str | None = None, crs: str | None = None, bounds: list[float] | None = None,
                 points: list[dict] | None = None) -> dict:
    """Write `picture` as a GeoTIFF at `out`. -> {width, height, crs, how, rms_m?}"""
    from PIL import Image
    from rasterio.crs import CRS

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(picture)
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise GeorefError(f"Can't read the picture: {exc}")
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    info: dict = {"width": w, "height": h}

    if world:
        transform = read_world_file(world)
        try:
            c = CRS.from_wkt(prj) if prj else CRS.from_user_input(crs) if crs else None
        except Exception:  # noqa: BLE001
            raise GeorefError("Can't read the .prj file's coordinate system")
        if c is None:
            raise GeorefError("The world file has no .prj next to it: choose its coordinate system")
        info.update(how="world file")
    elif aux_xml:
        transform, c = _from_aux(aux_xml)
        info.update(how="aux.xml")
    else:
        transform, c, how = place(w, h, bounds, points)
        info.update(how)
    write_rgb(out, rgb, transform, c)
    info["crs"] = c.to_string()
    return info


def place(w: int, h: int, bounds=None, points=None):
    """Transform and CRS (EPSG:3857) for a w x h image from its edges or control points."""
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    if points:
        transform, rms = fit_control_points(points)
        return transform, CRS.from_epsg(3857), {"how": "control points", "rms_m": round(rms, 2)}
    if bounds:
        west, south, east, north = bounds
        if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
            raise GeorefError("Give the image's edges as west < east, south < north")
        x0, y0 = merc(west, south)
        x1, y1 = merc(east, north)
        return from_bounds(x0, y0, x1, y1, w, h), CRS.from_epsg(3857), {"how": "edges"}
    raise GeorefError("This picture has no georeference: give its edges or place control points")


def write_rgb(out: Path, rgb: np.ndarray, transform, crs) -> None:
    import rasterio

    h, w = rgb.shape[:2]
    with rasterio.open(out, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8", crs=crs,
                       transform=transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256,
                       photometric="RGB") as dst:
        dst.write(rgb.transpose(2, 0, 1))


def georeference_raster(src: Path, out: Path, bounds=None, points=None) -> dict:
    """A library raster without a CRS (a picture saved as .tif) placed by its edges or
    control points, written as a new RGB GeoTIFF at `out`."""
    import rasterio

    with rasterio.open(src) as ds:
        if ds.crs is not None and not ds.transform.is_identity:
            raise GeorefError("This image is already georeferenced")
        n = min(ds.count, 3)
        arr = ds.read(list(range(1, n + 1)))
        dtype = ds.dtypes[0]
    if n < 3:
        arr = np.repeat(arr[:1], 3, axis=0)
    if dtype != "uint8":
        lo, hi = np.percentile(arr, (1, 99))
        arr = np.clip((arr - lo) * 255.0 / max(hi - lo, 1e-9), 0, 255)
    rgb = arr.astype(np.uint8).transpose(1, 2, 0)
    h, w = rgb.shape[:2]
    transform, c, how = place(w, h, bounds, points)
    write_rgb(out, rgb, transform, c)
    return {"width": w, "height": h, "crs": c.to_string(), **how}


def _from_aux(text: str):
    """GeoTransform and SRS from a GDAL .aux.xml."""
    import re

    from affine import Affine
    from rasterio.crs import CRS

    gt = re.search(r"<GeoTransform>([^<]+)</GeoTransform>", text)
    srs = re.search(r"<SRS[^>]*>([^<]+)</SRS>", text)
    if not gt or not srs:
        raise GeorefError("The .aux.xml has no GeoTransform and SRS")
    v = [float(x) for x in gt.group(1).replace(",", " ").split()]
    import html
    return Affine.from_gdal(*v[:6]), CRS.from_user_input(html.unescape(srs.group(1)).strip())

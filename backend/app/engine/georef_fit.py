"""Georeferencing a picture from control points, as in ArcGIS Pro.

A control point pairs a pixel of the picture (col, row) with its place on the
map (lon, lat). The map side is worked in Web Mercator metres (EPSG:3857), the
plane the output is written in. Transformations, with the fewest points each:

  similarity  2   shift, one scale, rotation           (keeps the shape)
  affine      3   1st order: also stretch and shear
  projective  4   a tilted, perspective view
  poly2       6   2nd order polynomial: gentle bends

Each point's residual is how far, in metres, the fitted model puts its pixel
from where it was placed; RMS sums them up. The picture is then resampled
north-up (bilinear) onto a grid at its own ground resolution, strip by strip,
so a large picture doesn't need a full-size coordinate map in memory.

Auto points: ORB features of the picture are matched with a reference image
that already has coordinates (one in the library, where the picture is roughly
placed); matches agreeing on one projective model (RANSAC) become points.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from app.engine.georef_image import GeorefError, R, merc

MIN_POINTS = {"similarity": 2, "affine": 3, "projective": 4, "poly2": 6}


def unmerc(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)


def _terms(kind: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    one = np.ones_like(x)
    if kind == "poly2":
        return np.stack([one, x, y, x * x, x * y, y * y], axis=1)
    return np.stack([one, x, y], axis=1)


class Model:
    """A fitted mapping from one plane to another: apply(x, y) -> (u, v)."""

    def __init__(self, kind: str, params):
        self.kind, self.p = kind, params

    def apply(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.kind == "projective":
            h = self.p
            w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
            return (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w, (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w
        if self.kind == "similarity":                 # picture rows run down, map y up: a mirror
            a, b, c, d = self.p
            return a * x + b * y + c, b * x - a * y + d
        cu, cv = self.p
        t = _terms(self.kind, x.ravel(), y.ravel())
        return (t @ cu).reshape(x.shape), (t @ cv).reshape(x.shape)


class Normed:
    """A model fitted on centred, scaled coordinates (map metres are millions: a
    projective or 2nd order fit on them is ill-conditioned)."""

    def __init__(self, inner: Model, s_mean, s_scale, d_mean, d_scale):
        self.kind, self.inner = inner.kind, inner
        self.sm, self.ss, self.dm, self.ds = s_mean, s_scale, d_mean, d_scale

    def apply(self, x, y):
        u, v = self.inner.apply((np.asarray(x, float) - self.sm[0]) / self.ss, (np.asarray(y, float) - self.sm[1]) / self.ss)
        return u * self.ds + self.dm[0], v * self.ds + self.dm[1]


def fit(kind: str, src: np.ndarray, dst: np.ndarray) -> Normed:
    """Least squares from src (N, 2) to dst (N, 2)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    ss = float(np.sqrt(((src - sm) ** 2).sum(axis=1).mean())) or 1.0
    ds = float(np.sqrt(((dst - dm) ** 2).sum(axis=1).mean())) or 1.0
    return Normed(_fit((kind), (src - sm) / ss, (dst - dm) / ds), sm, ss, dm, ds)


def _fit(kind: str, src: np.ndarray, dst: np.ndarray) -> Model:
    n = len(src)
    if kind not in MIN_POINTS:
        raise GeorefError(f"Unknown transformation {kind!r}")
    if n < MIN_POINTS[kind]:
        raise GeorefError(f"{kind.capitalize()} needs at least {MIN_POINTS[kind]} control points")
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    if kind == "similarity":
        a = np.zeros((2 * n, 4))
        a[0::2] = np.stack([x, y, np.ones(n), np.zeros(n)], axis=1)
        a[1::2] = np.stack([-y, x, np.zeros(n), np.ones(n)], axis=1)
        b = np.empty(2 * n)
        b[0::2], b[1::2] = u, v
        p, *_ = np.linalg.lstsq(a, b, rcond=None)
        return Model(kind, p)
    if kind == "projective":
        a = []
        for (xi, yi), (ui, vi) in zip(src, dst):
            a.append([-xi, -yi, -1, 0, 0, 0, ui * xi, ui * yi, ui])
            a.append([0, 0, 0, -xi, -yi, -1, vi * xi, vi * yi, vi])
        _, _, vt = np.linalg.svd(np.asarray(a, float))
        h = vt[-1].reshape(3, 3)
        return Model(kind, h / h[2, 2])
    t = _terms(kind, x, y)
    if np.linalg.matrix_rank(t) < t.shape[1]:
        raise GeorefError("The control points are too close to a line: spread them over the picture")
    cu, *_ = np.linalg.lstsq(t, u, rcond=None)
    cv, *_ = np.linalg.lstsq(t, v, rcond=None)
    return Model(kind, (cu, cv))


def _split(points: list[dict]):
    if not points:
        raise GeorefError("Add control points first")
    px = np.array([p["px"] for p in points], float)
    mp = np.array([merc(*p["lonlat"]) for p in points], float)
    return px, mp


def evaluate(points: list[dict], kind: str, width: int, height: int) -> dict:
    """Residuals (m) of each point, RMS, and where the picture's corners land (lon/lat)."""
    px, mp = _split(points)
    fwd = fit(kind, px, mp)
    u, v = fwd.apply(px[:, 0], px[:, 1])
    res = np.hypot(u - mp[:, 0], v - mp[:, 1])
    cx, cy = fwd.apply(np.array([0, width, width, 0], float), np.array([0, 0, height, height], float))
    exact = len(points) == MIN_POINTS[kind]
    return {"residuals_m": [round(float(r), 3) for r in res], "rms_m": round(float(np.sqrt(np.mean(res ** 2))), 3),
            "corners": [list(unmerc(a, b)) for a, b in zip(cx, cy)], "exact": exact}


def warp(src: Path, out: Path, points: list[dict], kind: str, max_side: int = 30000) -> dict:
    """Resample the picture north-up in EPSG:3857 and write an RGB GeoTIFF."""
    import cv2
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    with rasterio.open(src) as ds:
        n = min(ds.count, 3)
        arr = ds.read(list(range(1, n + 1)))
    if n < 3:
        arr = np.repeat(arr[:1], 3, axis=0)
    if arr.dtype != np.uint8:
        lo, hi = np.percentile(arr, (1, 99))
        arr = np.clip((arr - lo) * 255.0 / max(hi - lo, 1e-9), 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(arr.transpose(1, 2, 0))
    h, w = img.shape[:2]
    px, mp = _split(points)
    fwd = fit(kind, px, mp)
    inv = fit(kind, mp, px)                          # map -> picture, for resampling
    # the footprint, from the edges (not only the corners: 2nd order bends them)
    t = np.linspace(0, 1, 33)
    ex = np.concatenate([t * w, np.full_like(t, w), (1 - t) * w, np.zeros_like(t)])
    ey = np.concatenate([np.zeros_like(t), t * h, np.full_like(t, h), (1 - t) * h])
    fx, fy = fwd.apply(ex, ey)
    x0, x1, y0, y1 = fx.min(), fx.max(), fy.min(), fy.max()
    # ground size of one picture pixel, from the model at the centre
    cx, cy = fwd.apply(np.array([w / 2, w / 2 + 1, w / 2]), np.array([h / 2, h / 2, h / 2 + 1]))
    gsd = max(1e-3, math.sqrt(abs((cx[1] - cx[0]) * (cy[2] - cy[0]) - (cy[1] - cy[0]) * (cx[2] - cx[0]))))
    ow, oh = int(math.ceil((x1 - x0) / gsd)), int(math.ceil((y1 - y0) / gsd))
    if max(ow, oh) > max_side:
        gsd *= max(ow, oh) / max_side
        ow, oh = int(math.ceil((x1 - x0) / gsd)), int(math.ceil((y1 - y0) / gsd))
    transform = from_origin(x0, y1, gsd, gsd)
    xs = (x0 + (np.arange(ow) + 0.5) * gsd).astype(np.float64)
    with rasterio.open(out, "w", driver="GTiff", width=ow, height=oh, count=4, dtype="uint8",
                       crs=CRS.from_epsg(3857), transform=transform, compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256, photometric="RGB", alpha="YES") as dst:
        step = max(16, min(1024, 4_000_000 // max(ow, 1)))
        for r0 in range(0, oh, step):
            rows = min(step, oh - r0)
            ys = y1 - (r0 + np.arange(rows) + 0.5) * gsd
            gx, gy = np.meshgrid(xs, ys)
            sx, sy = inv.apply(gx, gy)
            sx, sy = sx.astype(np.float32), sy.astype(np.float32)
            part = cv2.remap(img, sx - 0.5, sy - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            inside = ((sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)).astype(np.uint8) * 255
            window = rasterio.windows.Window(0, r0, ow, rows)
            dst.write(part.transpose(2, 0, 1), indexes=[1, 2, 3], window=window)
            dst.write(inside, indexes=4, window=window)
    info = evaluate(points, kind, w, h)
    info.update(width=ow, height=oh, crs="EPSG:3857", how=f"control points ({kind})", gsd_m=round(gsd, 3))
    return info


def auto_points(src: Path, ref: Path, corners: list[list[float]], max_points: int = 24) -> list[dict]:
    """Control points found by matching the picture with a georeferenced reference
    image over the picture's rough footprint (corners: 4 lon/lat, top-left first)."""
    import cv2
    import rasterio
    from rasterio.warp import transform as tx
    from rasterio.windows import from_bounds

    from app.engine.raster_prep import plan_rgb, read_rgb

    side = 1600
    with rasterio.open(src) as ds:
        h, w = ds.height, ds.width
        s1 = max(1.0, max(w, h) / side)
        a = ds.read(list(range(1, min(ds.count, 3) + 1)), out_shape=(min(ds.count, 3), round(h / s1), round(w / s1)))
    pic = cv2.cvtColor(np.ascontiguousarray(a.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY) if a.shape[0] == 3 else a[0]
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    pad_x, pad_y = (max(lons) - min(lons)) * 0.25, (max(lats) - min(lats)) * 0.25
    box = (min(lons) - pad_x, min(lats) - pad_y, max(lons) + pad_x, max(lats) + pad_y)
    with rasterio.open(ref) as ds:
        xs, ys = tx("EPSG:4326", ds.crs, [box[0], box[2]], [box[1], box[3]])
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), ds.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, ds.width, ds.height))
        s2 = max(1.0, max(win.width, win.height) / side)
        oh, ow = max(1, round(win.height / s2)), max(1, round(win.width / s2))
        rgb, _ = read_rgb(ds, plan_rgb(str(ref)), window=win, out_shape=(oh, ow))
        ref_t = ds.window_transform(win) * rasterio.Affine.scale(win.width / ow, win.height / oh)
        ref_crs = ds.crs
    refg = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(6000)
    k1, d1 = orb.detectAndCompute(pic, None)
    k2, d2 = orb.detectAndCompute(refg, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        raise GeorefError("Too few features to match: place the picture closer by hand, or add points")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n2 in (p for p in matches if len(p) == 2) if m.distance < 0.8 * n2.distance]
    if len(good) < 8:
        raise GeorefError("The picture and the reference don't match well enough: place it closer by hand, or add points")
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    hm, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    if hm is None or mask.sum() < 8:
        raise GeorefError("No consistent match with the reference: place it closer by hand, or add points")
    keep = np.flatnonzero(mask.ravel())
    # spread the points: the best match in each cell of a 5 x 5 grid over the picture
    cells = {}
    for i in keep:
        cx, cy = p1[i]
        key = (int(cx * 5 / pic.shape[1]), int(cy * 5 / pic.shape[0]))
        if key not in cells or good[i].distance < good[cells[key]].distance:
            cells[key] = i
    out = []
    for i in list(cells.values())[:max_points]:
        mx, my = ref_t * (float(p2[i][0]), float(p2[i][1]))
        lon, lat = tx(ref_crs, "EPSG:4326", [mx], [my])
        out.append({"px": [round(float(p1[i][0]) * s1, 2), round(float(p1[i][1]) * s1, 2)],
                    "lonlat": [round(lon[0], 8), round(lat[0], 8)], "auto": True})
    return out

"""Open building footprints made into training samples on the user's own image.

The footprints were traced on other, older imagery, so they are not labels as
they come. Four steps make them fit this image:

  align   one shift for the whole set: the footprint outlines are slid over the
          image's edges (within ±ALIGN_M) to where they line up best
  snap    with SAM installed, each footprint becomes a box prompt and SAM draws
          the roof as it is in this image
  clean   SAM's outline and the footprint agree (IoU >= KEEP_IOU): a sample.
          Partly (UNSURE_IOU..KEEP_IOU): unsure. Not at all: dropped (pulled
          down, or never there)
  areas   training areas are cut where every footprint was kept, so a building
          missing from the dataset (built since) is never taught as ground

Coordinates go through the label store's own lon/lat <-> pixel mapping, so the
samples sit exactly where labels drawn by hand would.
"""
from __future__ import annotations

import math

import numpy as np

ALIGN_M = 8.0          # search the shift within this many metres
ALIGN_GSD = 0.3        # metres per pixel the alignment works at (coarser images as they are)
ALIGN_MAX_SIDE = 4096
KEEP_IOU = 0.5
UNSURE_IOU = 0.25
CELL_M = 40.0          # training areas are made of cells this big
SAM_GSD = 0.25         # SAM sees buildings at about this many metres per pixel
SAM_VIEW = 1024


def _poly_iou(a, b) -> float:
    from shapely.geometry import Polygon
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    if pa.is_empty or pb.is_empty:
        return 0.0
    u = pa.union(pb).area
    return pa.intersection(pb).area / u if u else 0.0


def estimate_shift(grad: np.ndarray, rings_px: list, radius: int) -> tuple[int, int, float]:
    """The (dx, dy) that lays the outlines on the image's edges, and how sure (peak / no-shift score).

    grad: edge strength (H, W) float32; rings in the same pixels. (0, 0, 1.0) when unsure."""
    import cv2

    h, w = grad.shape
    mask = np.zeros((h, w), np.uint8)
    for r in rings_px:
        pts = np.round(np.asarray(r, dtype=np.float64)).astype(np.int32)
        cv2.polylines(mask, [pts], True, 255, 1)
    if not mask.any() or float(grad.max()) <= 0:
        return 0, 0, 1.0
    g = cv2.copyMakeBorder(grad.astype(np.float32), radius, radius, radius, radius, cv2.BORDER_CONSTANT, value=0)
    res = cv2.matchTemplate(g, (mask > 0).astype(np.float32), cv2.TM_CCORR)
    _, peak, _, loc = cv2.minMaxLoc(res)
    zero = float(res[radius, radius])
    ratio = peak / zero if zero > 0 else (math.inf if peak > 0 else 1.0)
    if ratio < 1.03:                                     # no clear best place: leave them where they are
        return 0, 0, float(ratio)
    # the template sits at loc in the padded image: shift = loc - radius
    return int(loc[0] - radius), int(loc[1] - radius), float(ratio)


def _edges(rgb: np.ndarray) -> np.ndarray:
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    hi = float(np.percentile(m, 99)) or 1.0
    return np.clip(m / hi, 0, 1)


def train_cells(rings_px: list, status: list[str], width: int, height: int, cell_px: int) -> list[list[list[float]]]:
    """Rectangles (pixel rings) over cells holding kept samples and nothing unsure or dropped,
    adjacent cells of a row joined into one."""
    nx, ny = math.ceil(width / cell_px), math.ceil(height / cell_px)
    good = np.zeros((ny, nx), bool)
    bad = np.zeros((ny, nx), bool)
    for ring, st in zip(rings_px, status):
        r = np.asarray(ring, dtype=float)
        c0, c1 = int(max(0, r[:, 0].min()) // cell_px), int(min(width - 1, r[:, 0].max()) // cell_px)
        r0, r1 = int(max(0, r[:, 1].min()) // cell_px), int(min(height - 1, r[:, 1].max()) // cell_px)
        if c1 < 0 or r1 < 0 or c0 >= nx or r0 >= ny:
            continue
        tgt = good if st == "sample" else bad
        tgt[max(0, r0):min(ny, r1 + 1), max(0, c0):min(nx, c1 + 1)] = True
    ok = good & ~bad
    out = []
    for j in range(ny):
        i = 0
        while i < nx:
            if not ok[j, i]:
                i += 1
                continue
            k = i
            while k + 1 < nx and ok[j, k + 1]:
                k += 1
            x0, x1 = i * cell_px, min(width, (k + 1) * cell_px)
            y0, y1 = j * cell_px, min(height, (j + 1) * cell_px)
            out.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
            i = k + 1
    return out


def _sam_outlines(path: str, rings_px: list, width: int, height: int, gsd: float, progress=None) -> list:
    """SAM's outline (pixel ring, or None) for each footprint, the footprint as a box prompt."""
    from app.engine import click_segment
    from app.engine.shapes import mask_to_polygon

    view = int(min(4096, max(SAM_VIEW, SAM_VIEW * SAM_GSD / max(gsd, 1e-3))))
    groups: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rings_px):
        a = np.asarray(r, float)
        groups.setdefault((int(a[:, 0].mean() // view), int(a[:, 1].mean() // view)), []).append(i)
    out: list = [None] * len(rings_px)
    for n, ids in enumerate(groups.values()):
        boxes = [np.asarray(rings_px[i], float) for i in ids]
        x0 = max(0, int(min(b[:, 0].min() for b in boxes)) - 16)
        y0 = max(0, int(min(b[:, 1].min() for b in boxes)) - 16)
        x1 = min(width, int(max(b[:, 0].max() for b in boxes)) + 16)
        y1 = min(height, int(max(b[:, 1].max() for b in boxes)) + 16)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        window = (x0, y0, x1 - x0, y1 - y0)
        with click_segment._lock:
            eng, emb, scale, _ = click_segment._embedded(path, window, "cpu")
            for i, b in zip(ids, boxes):
                pts = np.array([[(b[:, 0].min() - x0) / scale, (b[:, 1].min() - y0) / scale],
                                [(b[:, 0].max() - x0) / scale, (b[:, 1].max() - y0) / scale]], np.float32)
                try:
                    mask, _score = eng.decode(emb, pts, np.array([2, 3], np.float32))
                except Exception:  # noqa: BLE001 - one bad prompt doesn't stop the rest
                    continue
                poly = mask_to_polygon(mask, seed_xy=tuple(pts.mean(axis=0)), fill_holes_px2=0,
                                       offset=(x0, y0), scale=scale)
                if poly is not None and not poly.is_empty:
                    poly = poly.simplify(max(1.0, 0.15 / max(gsd, 1e-3)))
                    out[i] = [list(c) for c in poly.exterior.coords]
        if progress:
            progress(n + 1, len(groups))
    return out


def make_samples(path: str, entry: dict, features: list[dict], snap: bool | None = None, progress=None) -> dict:
    """-> {samples, dropped, unsure, train_areas (all lon/lat rings), shift_px, shift_m, snapped, stats}."""
    import rasterio

    from app.annotations.store import lonlat_to_pixel, pixel_to_lonlat
    from app.engine.raster_prep import plan_rgb, read_rgb
    from app.engine.segmentation_run import ground_gsd_m

    bounds, width, height = entry["bounds_wgs84"], int(entry["width"]), int(entry["height"])
    rings = []
    for f in features:
        g = f.get("geometry") or {}
        if g.get("type") != "Polygon":
            continue
        px = [list(lonlat_to_pixel(lon, lat, bounds, width, height)) for lon, lat in g["coordinates"][0]]
        a = np.asarray(px)
        if a[:, 0].max() <= 0 or a[:, 0].min() >= width or a[:, 1].max() <= 0 or a[:, 1].min() >= height:
            continue
        rings.append(px)
    if not rings:
        raise ValueError("No buildings from this source fall on the image")
    gsd = ground_gsd_m(path) or 0.3
    say = progress or (lambda *_: None)

    # 1. align: one shift for all, found on a reduced copy
    say("align", 0)
    f = max(1.0, ALIGN_GSD / gsd, max(width, height) / ALIGN_MAX_SIDE)
    oh, ow = max(1, round(height / f)), max(1, round(width / f))
    plan = plan_rgb(path)
    with rasterio.open(path) as ds:
        rgb, _valid = read_rgb(ds, plan, out_shape=(oh, ow))
    small = [[[x / f, y / f] for x, y in r] for r in rings]
    dx, dy, sure = estimate_shift(_edges(rgb), small, max(2, round(ALIGN_M / (gsd * f))))
    sx, sy = dx * f, dy * f
    rings = [[[x + sx, y + sy] for x, y in r] for r in rings]
    say("align", 1)

    # 2. snap with SAM, 3. clean
    if snap is None or snap:
        from app.engine import click_segment
        ready = bool(click_segment.status()["ready"])
        if snap and not ready:
            raise ValueError("Snap needs SAM: install it from the Label tools first")
        snap = ready
    status = ["sample"] * len(rings)
    outlines = rings
    if snap:
        sam = _sam_outlines(path, rings, width, height, gsd, progress=lambda d, t: say("snap", d / t))
        outlines = []
        for i, (r, s) in enumerate(zip(rings, sam)):
            iou = _poly_iou(r, s) if s and len(s) >= 4 else 0.0
            status[i] = "sample" if iou >= KEEP_IOU else "unsure" if iou >= UNSURE_IOU else "dropped"
            outlines.append(s if status[i] == "sample" else r)

    # 4. training areas
    cells = train_cells(outlines, status, width, height, max(32, round(CELL_M / gsd)))
    to_ll = lambda ring: [list(pixel_to_lonlat(x, y, bounds, width, height)) for x, y in ring]  # noqa: E731
    by = {"sample": [], "unsure": [], "dropped": []}
    for o, st in zip(outlines, status):
        by[st].append(to_ll(o))
    return {
        "samples": by["sample"], "unsure": by["unsure"], "dropped": by["dropped"],
        "train_areas": [to_ll(c) for c in cells],
        "shift_px": [round(sx, 1), round(sy, 1)], "shift_m": round(math.hypot(sx, sy) * gsd, 2),
        "shift_dir": _compass(sx, -sy) if (sx or sy) else None, "align_sure": round(sure, 3),
        "snapped": bool(snap), "gsd_m": round(gsd, 4),
        "stats": {"footprints": len(rings), "samples": len(by["sample"]), "unsure": len(by["unsure"]),
                  "dropped": len(by["dropped"]), "train_areas": len(cells)},
    }


def _compass(x: float, y: float) -> str:
    a = (math.degrees(math.atan2(x, y)) + 360) % 360
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((a + 22.5) // 45) % 8]

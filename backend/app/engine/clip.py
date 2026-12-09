"""Part of a GeoTIFF the user may use, cut to a drawn area, as a new GeoTIFF.

Read and written in blocks of rows, so a 400-megapixel drone image cut to a
few km2 never sits in memory whole. Pixels outside the area's polygon (inside
its bounding box) are masked with an internal mask, not painted black, so
the cut tiles and detections like the original. Same CRS, pixels and bands as
the source: no resampling.
"""
from __future__ import annotations

from pathlib import Path

BLOCK_ROWS = 1024


class ClipError(ValueError):
    pass


def clip_to_area(src_path: str, geometry: dict, dest: Path) -> dict:
    """geometry: a GeoJSON Polygon / MultiPolygon in lon/lat. -> {width, height, area_px}"""
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from rasterio.windows import Window, from_bounds, transform as window_transform

    with rasterio.open(src_path) as ds:
        if ds.crs is None:
            raise ClipError("This image has no coordinates yet: georeference it first")
        geom = transform_geom("EPSG:4326", ds.crs, geometry)
        xs, ys = [], []

        def walk(c):
            if isinstance(c[0], (int, float)):
                xs.append(c[0]); ys.append(c[1])
            else:
                for x in c:
                    walk(x)
        walk(geom["coordinates"])
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), ds.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, ds.width, ds.height)) if _overlaps(win, ds) else None
        if win is None or win.width < 2 or win.height < 2:
            raise ClipError("The drawn area is off this image")
        tf = window_transform(win, ds.transform)
        profile = ds.profile.copy()
        profile.update(driver="GTiff", width=int(win.width), height=int(win.height), transform=tf,
                       tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2 if ds.dtypes[0] in ("uint8", "uint16", "int16") else 1,
                       BIGTIFF="IF_SAFER")
        profile.pop("photometric", None)
        dest.parent.mkdir(parents=True, exist_ok=True)
        inside = 0
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(dest, "w", **profile) as out:
            for r0 in range(0, int(win.height), BLOCK_ROWS):
                h = min(BLOCK_ROWS, int(win.height) - r0)
                src_win = Window(win.col_off, win.row_off + r0, win.width, h)
                data = ds.read(window=src_win)
                block_tf = window_transform(Window(0, r0, win.width, h), tf)
                keep = geometry_mask([geom], out_shape=(h, int(win.width)), transform=block_tf, invert=True)
                src_mask = ds.dataset_mask(window=src_win) > 0
                keep &= src_mask
                inside += int(keep.sum())
                out.write(data, window=Window(0, r0, win.width, h))
                out.write_mask((keep * 255).astype(np.uint8), window=Window(0, r0, win.width, h))
            if ds.descriptions:
                out.descriptions = ds.descriptions
    if inside == 0:
        dest.unlink(missing_ok=True)
        raise ClipError("The drawn area has no image pixels")
    return {"width": int(win.width), "height": int(win.height), "area_px": inside}


def _overlaps(win, ds) -> bool:
    return not (win.col_off >= ds.width or win.row_off >= ds.height or win.col_off + win.width <= 0 or win.row_off + win.height <= 0)


def valid_footprint_wgs84(path: str, max_side: int = 1024):
    """Where the image has pixels, as a lon/lat shapely geometry (a rotated or
    irregular image is not its bounding box). Read from a reduced mask."""
    import rasterio
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with rasterio.open(path) as ds:
        if ds.crs is None:
            return None
        f = max(1, int(max(ds.width, ds.height) / max_side))
        h, w = max(1, ds.height // f), max(1, ds.width // f)
        m = ds.dataset_mask(out_shape=(h, w))
        tf = ds.transform * ds.transform.scale(ds.width / w, ds.height / h)
        polys = [shape(transform_geom(ds.crs, "EPSG:4326", g)) for g, v in shapes((m > 0).astype("uint8"), transform=tf) if v == 1]
    return unary_union(polys).buffer(0) if polys else None

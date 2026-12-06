"""Building footprints from open datasets, for an area or an image's extent.

No detection: the outlines come from published datasets, each written with its
licence so an export carries it.

  microsoft  Global ML Building Footprints. One gzipped GeoJSON-lines file per
             zoom-9 Web Mercator tile, listed in dataset-links.csv. Each building
             has a confidence and, where known, a height. CDLA-Permissive-2.0,
             which allows training models on it.
  osm        OpenStreetMap through the Overpass API, as mapped right now. ODbL.
  overture   Overture Maps buildings (OSM, Microsoft, Google, Esri merged),
             read with DuckDB from the GeoParquet release. ODbL.

Downloaded files are kept in data/cache/footprints, so a second run over the
same place is offline. Buildings are never clipped: one touching the area comes
whole, as in terra-lab's footprint tool this follows.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

MAX_KM2 = 200.0
MAX_BUILDINGS = 150_000
UA = {"User-Agent": "Syntra-AI (building footprints)"}

MS_LINKS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
# public Overpass servers, tried in turn (one is often at capacity)
OVERPASS = [u.strip() for u in os.getenv(
    "SYNTRA_OVERPASS_URL", "https://overpass-api.de/api/interpreter,https://overpass.private.coffee/api/interpreter,"
    "https://overpass.kumi.systems/api/interpreter").split(",") if u.strip()]
OVERTURE_STAC = "https://stac.overturemaps.org/catalog.json"

SOURCES = {
    "microsoft": {"name": "Microsoft", "licence": "CDLA-Permissive-2.0",
                  "attribution": "Microsoft Global ML Building Footprints", "train_ok": True},
    "osm": {"name": "OpenStreetMap", "licence": "ODbL-1.0",
            "attribution": "© OpenStreetMap contributors", "train_ok": True},
    "overture": {"name": "Overture", "licence": "ODbL-1.0",
                 "attribution": "© OpenStreetMap contributors, Overture Maps Foundation", "train_ok": True},
}
MODEL_SOURCE = {"footprints_microsoft": "microsoft", "footprints_osm": "osm", "footprints_overture": "overture"}


class FootprintError(RuntimeError):
    pass


# ------------------------------------------------------------------ geometry
def bbox_km2(bbox) -> float:
    w, s, e, n = bbox
    k = 111.32 * math.cos(math.radians((s + n) / 2))
    return abs(e - w) * k * abs(n - s) * 111.32


def check_bbox(bbox) -> list[float]:
    w, s, e, n = (float(v) for v in bbox)
    if not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
        raise FootprintError("The area is not a valid lon/lat box (it may cross the antimeridian)")
    km2 = bbox_km2((w, s, e, n))
    if km2 > MAX_KM2:
        raise FootprintError(f"The area is {km2:.0f} km². Draw one up to {MAX_KM2:.0f} km²")
    return [w, s, e, n]


def _ring_bbox(ring):
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _touches(ring, bbox) -> bool:
    x0, y0, x1, y1 = _ring_bbox(ring)
    return not (x1 < bbox[0] or x0 > bbox[2] or y1 < bbox[1] or y0 > bbox[3])


def _outer_rings(geom: dict) -> list:
    if not geom:
        return []
    if geom.get("type") == "Polygon":
        return [geom["coordinates"]]
    if geom.get("type") == "MultiPolygon":
        return list(geom["coordinates"])
    return []


def quadkeys(bbox, z: int = 9) -> list[str]:
    """Zoom-z Web Mercator quadkeys of the tiles that cover the box."""
    def tile(lon, lat):
        n = 2 ** z
        x = int((lon + 180) / 360 * n)
        la = math.radians(max(-85.05, min(85.05, lat)))
        y = int((1 - math.log(math.tan(la) + 1 / math.cos(la)) / math.pi) / 2 * n)
        return min(n - 1, max(0, x)), min(n - 1, max(0, y))

    x0, y1 = tile(bbox[0], bbox[1])
    x1, y0 = tile(bbox[2], bbox[3])
    out = []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            q = ""
            for i in range(z, 0, -1):
                m = 1 << (i - 1)
                q += str((1 if x & m else 0) + (2 if y & m else 0))
            out.append(q)
    return out


# ------------------------------------------------------------------ download
def _get(url: str, timeout: float = 120, data: bytes | None = None) -> bytes:
    req = urllib.request.Request(url, data=data, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 - fixed https sources
            return r.read()
    except OSError as exc:
        host = urllib.parse.urlparse(url).netloc
        raise FootprintError(f"{host} didn't answer from this computer ({exc}). Check the internet connection") from exc


def _cached(cache: Path, name: str, url: str, max_age_days: float | None = None, get=_get) -> bytes:
    p = cache / name
    if p.exists() and (max_age_days is None or time.time() - p.stat().st_mtime < max_age_days * 86400):
        return p.read_bytes()
    body = get(url)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(p)
    return body


# ------------------------------------------------------------------ sources
def fetch_microsoft(bbox, cache: Path, get=_get, progress=None) -> list[dict]:
    links = _cached(cache / "microsoft", "dataset-links.csv", MS_LINKS, max_age_days=30, get=get).decode("utf-8")
    want = set(quadkeys(bbox))
    rows = []
    header = None
    for line in links.splitlines():
        cols = line.split(",")
        if header is None:
            header = [c.strip() for c in cols]
            continue
        rec = dict(zip(header, cols))
        if rec.get("QuadKey", "").strip() in want:
            rows.append(rec)
    if not rows:
        raise FootprintError("Microsoft has no buildings for this country. Use Overture or OpenStreetMap")
    out = []
    for i, rec in enumerate(rows):
        name = f"{rec['Location'].strip()}_{rec['QuadKey'].strip()}.csv.gz".replace("/", "_")
        raw = gzip.decompress(_cached(cache / "microsoft", name, rec["Url"].strip(), get=get))
        for line in io.StringIO(raw.decode("utf-8")):
            line = line.strip()
            if not line:
                continue
            try:
                f = json.loads(line)
            except ValueError:
                continue
            p = f.get("properties") or {}
            for ring in _outer_rings(f.get("geometry")):
                if ring and _touches(ring[0], bbox):
                    conf = p.get("confidence")
                    h = p.get("height")
                    out.append(_feature(ring, "microsoft",
                                        score=conf if isinstance(conf, (int, float)) and conf >= 0 else None,
                                        height_m=h if isinstance(h, (int, float)) and h > 0 else None))
                    if len(out) > MAX_BUILDINGS:
                        raise FootprintError(f"More than {MAX_BUILDINGS:,} buildings here. Draw a smaller area")
        if progress:
            progress(i + 1, len(rows))
    return out


def fetch_osm(bbox, cache: Path, get=_get, progress=None) -> list[dict]:
    w, s, e, n = bbox
    q = (f"[out:json][timeout:180];(way[\"building\"]({s},{w},{n},{e});"
         f"relation[\"building\"][\"type\"=\"multipolygon\"]({s},{w},{n},{e}););out geom;")
    d = None
    for url in OVERPASS:
        for attempt in range(2):
            try:
                body = get(url, data=urllib.parse.urlencode({"data": q}).encode())
                d = json.loads(body)
                if d.get("remark", "").lower().startswith(("runtime error", "error")):
                    d = None                                   # a server with a broken database
                    break
                break
            except (FootprintError, ValueError):
                d = None
                if attempt == 0:
                    time.sleep(2)
        if d is not None:
            break
    if d is None:
        raise FootprintError("OpenStreetMap's servers are busy right now. Try again in a few minutes, or use Overture")
    out = []
    for el in d.get("elements", []):
        tags = el.get("tags") or {}
        ways = [el.get("geometry")] if el.get("type") == "way" else \
            [m.get("geometry") for m in el.get("members", []) if m.get("role") == "outer"]
        for g in ways:
            if not g or len(g) < 4:
                continue
            ring = [[p["lon"], p["lat"]] for p in g]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            lv = tags.get("building:levels")
            out.append(_feature([ring], "osm", osm_id=f"{el['type']}/{el['id']}", building=tags.get("building"),
                                levels=int(lv) if str(lv).isdigit() else None))
    if progress:
        progress(1, 1)
    return out


def overture_release(get=_get) -> str:
    env = os.getenv("SYNTRA_OVERTURE_RELEASE")
    if env:
        return env
    import re
    cat = json.loads(get(OVERTURE_STAC, timeout=30))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.\d+", str(cat.get("latest", ""))):
        return cat["latest"]
    rels = sorted(m.group(0) for l in cat.get("links", []) if l.get("rel") == "child"
                  for m in [re.search(r"\d{4}-\d{2}-\d{2}\.\d+", l.get("href", ""))] if m)
    if not rels:
        raise FootprintError("Couldn't find the latest Overture release. Set SYNTRA_OVERTURE_RELEASE")
    return rels[-1]


def overture_files(rel: str, bbox, cache: Path, get=_get) -> list[str] | None:
    """The release's building files whose extent touches the box, from its STAC items
    (one small JSON per file, read once per release and kept). None: no index, read all."""
    from concurrent.futures import ThreadPoolExecutor

    idx = Path(cache) / "overture" / rel / "files.json"
    if idx.exists():
        files = json.loads(idx.read_text(encoding="utf-8"))
    else:
        base = f"https://stac.overturemaps.org/{rel}/buildings/building/"
        try:
            col = json.loads(get(base + "collection.json", timeout=30))
            hrefs = [urllib.parse.urljoin(base, l["href"]) for l in col.get("links", []) if l.get("rel") == "item"]
            if not hrefs:
                return None

            def one(h):
                it = json.loads(get(h, timeout=30))
                aws = (it.get("assets") or {}).get("aws", {}).get("href", "")
                key = aws.split(".amazonaws.com/", 1)[-1]
                return {"bbox": it["bbox"], "path": f"s3://overturemaps-us-west-2/{key}"}
            with ThreadPoolExecutor(16) as pool:
                files = list(pool.map(one, hrefs))
        except (FootprintError, ValueError, KeyError):
            return None
        idx.parent.mkdir(parents=True, exist_ok=True)
        idx.write_text(json.dumps(files), encoding="utf-8")
    w, s, e, n = bbox
    return [f["path"] for f in files if not (f["bbox"][2] < w or f["bbox"][0] > e or f["bbox"][3] < s or f["bbox"][1] > n)]


def fetch_overture(bbox, cache: Path, get=_get, progress=None) -> list[dict]:
    import importlib
    importlib.invalidate_caches()                        # installed from the interface while running
    try:
        import duckdb
    except ImportError as exc:
        raise FootprintError("Overture needs DuckDB: Install it under Source") from exc
    w, s, e, n = bbox
    rel = overture_release(get)
    import hashlib
    hit = Path(cache) / "overture" / rel / (hashlib.sha1(json.dumps([round(v, 6) for v in bbox]).encode()).hexdigest()[:16] + ".json")
    if hit.exists():                                     # the same box from this release: no second scan
        return json.loads(hit.read_text(encoding="utf-8"))
    # only the files whose extent touches the box (a few of the release's ~500), not a scan of all
    files = overture_files(rel, bbox, cache, get)
    src = ("[" + ",".join("'" + f.replace("'", "") + "'" for f in files) + "]" if files else
           f"'s3://overturemaps-us-west-2/release/{rel}/theme=buildings/type=building/*'")
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2';")
    rows = [] if files == [] else con.execute(
        f"SELECT ST_AsGeoJSON(geometry), height, num_floors FROM read_parquet({src}, hive_partitioning=1) "
        "WHERE bbox.xmin <= ? AND bbox.xmax >= ? AND bbox.ymin <= ? AND bbox.ymax >= ?", [e, w, n, s]).fetchall()
    out = []
    for g, h, fl in rows:
        for ring in _outer_rings(json.loads(g)):
            out.append(_feature(ring, "overture", height_m=h, levels=fl))
    hit.parent.mkdir(parents=True, exist_ok=True)
    hit.write_text(json.dumps(out), encoding="utf-8")
    if progress:
        progress(1, 1)
    return out


def microsoft_covers(bbox, cache: Path, get=_get) -> bool:
    """Does Microsoft have any file for this box (its list of zoom-9 tiles)?"""
    links = _cached(Path(cache) / "microsoft", "dataset-links.csv", MS_LINKS, max_age_days=30, get=get).decode("utf-8")
    want = set(quadkeys(bbox))
    return any(line.split(",")[1].strip() in want for line in links.splitlines()[1:] if line.count(",") >= 2)


FETCH = {"microsoft": fetch_microsoft, "osm": fetch_osm, "overture": fetch_overture}


def _feature(rings, source, score=None, **props) -> dict:
    p = {"class_name": "building", "source": source, **{k: v for k, v in props.items() if v is not None}}
    if score is not None:
        p["score"] = round(float(score), 3)
    return {"type": "Feature", "properties": p, "geometry": {"type": "Polygon", "coordinates": [rings[0]]}}


def fetch(source: str, bbox, cache: Path, get=_get, progress=None) -> list[dict]:
    if source not in FETCH:
        raise FootprintError(f"Unknown source '{source}'")
    return FETCH[source](check_bbox(bbox), Path(cache), get=get, progress=progress)


# ------------------------------------------------------------------ a run
def run_footprints(model_id: str, bbox, out_dir: Path, cache: Path, get=_get, progress=None, within=None) -> dict:
    """A results layer like a model's: <model_id>.geojson and its manifest.

    within: a lon/lat shapely geometry (an image's own footprint): buildings whose
    middle is outside it are left out, so a rotated image doesn't collect the
    buildings in the corners of its bounding box."""
    from app.engine.measure import measure_features

    t0 = time.time()
    source = MODEL_SOURCE[model_id]
    feats = fetch(source, bbox, cache, get=get, progress=progress)
    if within is not None and not within.is_empty:
        from shapely.geometry import shape
        from shapely.prepared import prep
        inside = prep(within)
        feats = [f for f in feats if inside.contains(shape(f["geometry"]).representative_point())]
    out_dir.mkdir(parents=True, exist_ok=True)
    gj = out_dir / f"{model_id}.geojson"
    fc = measure_features({"type": "FeatureCollection", "features": feats})
    info = SOURCES[source]
    fc["licence"], fc["attribution"] = info["licence"], info["attribution"]
    gj.write_text(json.dumps(fc), encoding="utf-8")
    manifest = {"model_id": model_id, "source": source, "count": len(feats), "crs": "EPSG:4326",
                "bbox": list(bbox), "licence": info["licence"], "attribution": info["attribution"],
                "clipped": False, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    mp = out_dir / f"{model_id}.manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"model_id": model_id, "device_used": "none", "device_reason": f"open data: {info['name']}",
            "tiles_processed": 1, "raw_detection_count": len(feats), "final_detection_count": len(feats),
            "duration_seconds": round(time.time() - t0, 2), "geojson_path": str(gj), "manifest_path": str(mp),
            "licence": info["licence"], "attribution": info["attribution"]}

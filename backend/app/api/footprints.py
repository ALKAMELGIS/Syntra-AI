"""Open building footprints: the sources, and footprints made into training samples.

A plain download is a Run (POST /api/predict with a footprints_* model and an
image or a bbox), so it lands in Analysis like any result. Samples are a job of
their own: footprints over the image -> align, snap, clean -> labels of class
"building" plus training areas, which Train then uses like hand-drawn labels.
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.core.image_library import find_entry_by_image_id
from app.core.jobs import get_store

router = APIRouter(prefix="/api/footprints", tags=["footprints"])
KIND = "footprint_samples"
TOOL = "footprints"


def cache_dir():
    return settings.DATA_DIR / "cache" / "footprints"


@router.get("/sources")
def sources(image_id: str | None = None):
    """The sources, and with an image, whether each has buildings there (`covers`; null = not known)."""
    from app.engine.footprints import MAX_KM2, SOURCES, microsoft_covers
    import importlib
    importlib.invalidate_caches()
    try:
        import duckdb  # noqa: F401
        duck = True
    except ImportError:
        duck = False
    covers = {}
    entry = find_entry_by_image_id(settings.UPLOAD_DIR, image_id) if image_id else None
    if entry and entry.get("bounds_wgs84"):
        try:
            covers["microsoft"] = microsoft_covers(image_bbox(entry), cache_dir())
        except Exception:  # noqa: BLE001 - offline: not known
            covers["microsoft"] = None
    return {"max_km2": MAX_KM2, "sources": [
        {"id": k, **v, "model_id": f"footprints_{k}", "available": k != "overture" or duck,
         "needs": None if k != "overture" or duck else "duckdb", "covers": covers.get(k)} for k, v in SOURCES.items()]}


class SamplesRequest(BaseModel):
    image_id: str
    source: str = "microsoft"
    snap: bool | None = None          # None: snap with SAM when it is installed
    class_name: str = "building"


def image_bbox(entry: dict) -> list[float]:
    b = entry["bounds_wgs84"]
    return [b["west"], b["south"], b["east"], b["north"]]


def _run(job_id: str, req: SamplesRequest, entry: dict) -> None:
    from app.annotations import store
    from app.engine.footprints import SOURCES, fetch
    from app.training.footprint_samples import make_samples

    jobs = get_store()
    jobs.update(job_id, status="processing", step="footprints")
    try:
        feats = fetch(req.source, image_bbox(entry), cache_dir())
        jobs.update(job_id, footprints=len(feats), step="align")
        res = make_samples(entry["path"], entry, feats, snap=req.snap,
                           progress=lambda step, frac: jobs.update(job_id, step=step, step_progress=round(frac, 2)))
        # this source's earlier samples on the image are replaced, hand-drawn labels stay
        keep = [a for a in store.load_annotations(entry["path"]) if a.get("tool") != TOOL]
        store.save_annotations(entry["path"], keep)
        extra = {"tool": TOOL, "shape": f"footprint {req.source}"}
        b, w, h = entry["bounds_wgs84"], entry["width"], entry["height"]
        store.add_many(entry["path"], [{"class_name": req.class_name, "points_lonlat": r} for r in res["samples"]], b, w, h, extra)
        store.add_many(entry["path"], [{"class_name": store.TRAIN_AREA, "points_lonlat": r} for r in res["train_areas"]], b, w, h, extra)
        info = SOURCES[req.source]
        preview = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"status": st}, "geometry": {"type": "Polygon", "coordinates": [r]}}
            for st in ("unsure", "dropped") for r in res[st]]}
        jobs.update(job_id, status="completed", step="done", result={
            **res["stats"], "shift_m": res["shift_m"], "shift_dir": res["shift_dir"], "align_sure": res["align_sure"],
            "snapped": res["snapped"], "gsd_m": res["gsd_m"], "class_name": req.class_name,
            "licence": info["licence"], "attribution": info["attribution"], "preview": preview})
    except Exception as exc:  # noqa: BLE001 - the job records why
        jobs.update(job_id, status="error", error=str(exc))


@router.post("/samples")
def start_samples(req: SamplesRequest, background_tasks: BackgroundTasks):
    from app.engine.footprints import SOURCES
    if req.source not in SOURCES:
        raise HTTPException(status_code=400, detail=f"Unknown source '{req.source}'")
    entry = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
    from app.core.auth import can_see_any, current_request
    r = current_request()
    if entry is None or (r is not None and not can_see_any(r, entry.get("owners"))):
        raise HTTPException(status_code=404, detail="Unknown image")
    if not entry.get("bounds_wgs84") or not entry.get("width"):
        raise HTTPException(status_code=409, detail="This image has no coordinates yet")
    name = (req.class_name or "building").strip()
    if not name or name.startswith("__"):
        raise HTTPException(status_code=400, detail="Choose a class name")
    req = req.model_copy(update={"class_name": name})
    job_id = str(uuid.uuid4())
    get_store().create(KIND, job_id=job_id, image_id=req.image_id, source=req.source, step="queued")
    background_tasks.add_task(_run, job_id, req, entry)
    return {"job_id": job_id, "status": "queued"}


@router.get("/samples/{job_id}")
def samples_status(job_id: str):
    job = get_store().get(job_id, KIND)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job

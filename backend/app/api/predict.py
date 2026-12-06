"""
Run-prediction endpoint.

Kicks off a detection run for one model against one uploaded image, tracks
progress in the persistent job store (app.core.jobs), and reports NOT_PRODUCTION_READY models honestly instead of
pretending to run them.
"""
from __future__ import annotations


import re
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel

from app.core.compute import DeviceOption
from app.core.config import settings
from app.core.jobs import get_store
from app.core.image_library import find_entry_by_image_id
from app.core.security import confine_path
from app.models.base import ModelStatus
from app.models.registry import get_metadata
from app.models.stats import record_run

router = APIRouter(prefix="/api/predict", tags=["predict"])

KIND = "predict"


class PredictRequest(BaseModel):
    # Preferred: the library id returned by POST /api/images. The server maps
    # it to a file inside UPLOAD_DIR, so clients never send raw paths.
    image_id: str | None = None
    # Legacy: a path, accepted only if it resolves inside an allowed data root.
    image_path: str | None = None
    model_id: str
    device: DeviceOption = DeviceOption.AUTO
    confidence_threshold: float | None = None
    tile_size: int = settings.DEFAULT_TILE_SIZE
    overlap: float = settings.DEFAULT_TILE_OVERLAP
    gpu_indices: list[int] | None = None  # restricts AUTO/GPU to these physical CUDA device indices
    rgb_bands: list[int] | None = None    # 1-based R,G,B band numbers; default chosen per file (see raster_prep)
    aoi: dict | None = None               # WGS84 GeoJSON Polygon/Feature drawn on the map; analyse only inside it
    index_bands: list[int] | None = None  # vegetation: [red, nir] for NDVI or [red, green, blue] for VARI
    index_threshold: float | None = None  # vegetation: index value above which a pixel counts as vegetation
    match_gsd: bool = True                # read tiles at the scale the model was trained at, when known
    bbox: list[float] | None = None       # open footprints only: [west, south, east, north] with no image


def _run_job(job_id: str, req: PredictRequest):
    jobs = get_store()
    jobs.update(job_id, status="processing")
    try:
        if req.model_id in INDEX_MODELS:
            _run_index_job(job_id, req)
            return
        if req.model_id in FOOTPRINT_MODELS:
            _run_footprints_job(job_id, req)
            return
        from app.models.packs import pack_for_model
        pack = pack_for_model(req.model_id)
        if pack is not None and pack.runtime == "geodeep_segmentor":
            _run_segmentation_job(job_id, req, pack)
            return
        from app.engine.pipeline import DetectionEngine
        from app.engine.raster_io import prefetch, count_tiles, iter_tiles, raster_crs_and_size
        from app.engine.raster_prep import plan_rgb
        from app.models.factory import build_model

        pinned = ((get_store().get(job_id) or {}).get("model_version") or "").split(" ")[0] or None
        model = build_model(req.model_id, version=pinned)
        engine = DetectionEngine(model)

        processed, skipped = {"n": 0}, {"n": 0}
        from app.engine.speed import Eta
        eta = Eta()
        total_ref = {"n": None}

        def progress(done, total):
            _check_stop(job_id)
            # done is None for an empty tile skipped before inference
            if done is not None:
                processed["n"] = done
            n = processed["n"] + skipped["n"]
            jobs.update(job_id, tiles_processed=n, tiles_empty=skipped["n"],
                        eta_seconds=eta.update(n, total_ref["n"]))

        source_crs, width, height = raster_crs_and_size(req.image_path)
        if req.match_gsd and hasattr(model, "preferred_tile_size"):
            # read tiles at the scale the model was trained at
            from app.engine.segmentation_run import ground_gsd_m
            matched = model.preferred_tile_size(ground_gsd_m(req.image_path))
            if matched:
                req = req.model_copy(update={"tile_size": matched})
                jobs.update(job_id, tile_size=req.tile_size, gsd_matched=True)
        aoi = None
        if req.aoi:
            from app.engine.aoi import prepare_aoi
            aoi = prepare_aoi(req.image_path, req.aoi, grid=(req.tile_size, req.overlap))
            width, height = aoi.window[2], aoi.window[3]
            jobs.update(job_id, aoi_area_m2=aoi.area_m2)
        model.nominal_tile = req.tile_size     # partial edge tiles are scaled like full ones
        tiles_total = count_tiles(width, height, req.tile_size, req.overlap) if aoi is None else \
            _count_aoi_tiles(req.image_path, aoi, req.tile_size, req.overlap)
        jobs.update(job_id, tiles_total=tiles_total)
        total_ref["n"] = tiles_total
        plan = plan_rgb(req.image_path, override=req.rgb_bands)
        jobs.update(job_id, rgb_plan=plan.to_dict())

        def on_skip():
            skipped["n"] += 1
            progress(None, None)

        # read the next tiles on a background thread while the model runs
        tiles = prefetch(iter_tiles(req.image_path, tile_size=req.tile_size, overlap=req.overlap,
                                    rgb_plan=plan, on_skip=on_skip,
                                    window=aoi.window if aoi else None,
                                    tile_filter=aoi.tile_intersects if aoi else None))
        out_dir = settings.RESULTS_DIR / job_id
        result = engine.run(
            tiles, out_dir, device_option=req.device,
            confidence_threshold=req.confidence_threshold, progress_cb=progress,
            allowed_gpu_indices=req.gpu_indices,
            source_crs=source_crs, tiles_total=tiles_total,
            keep_detection=(lambda d: aoi.contains_point(*d["centroid_geo"])) if aoi else None,
        )
        jobs.update(job_id, status="completed", result=result.__dict__, eta_seconds=0)
        from app.engine.speed import record as record_speed
        record_speed(settings.DATA_DIR, req.model_id, result.device_used, req.tile_size,
                     result.tiles_processed, result.duration_seconds)
        record_run(
            settings.DATA_DIR, req.model_id, status="completed",
            tiles_processed=result.tiles_processed, detection_count=result.final_detection_count,
            duration_seconds=result.duration_seconds, device=result.device_used,
        )
    except RunStopped:
        jobs.update(job_id, status="interrupted", error="Stopped", stopping=False)
        _STOP.discard(job_id)
        _refund(job_id)
    except Exception as exc:
        jobs.update(job_id, status="error", error=plain_error(exc))
        record_run(settings.DATA_DIR, req.model_id, status="error")
        _refund(job_id)


_STOP: set[str] = set()                     # runs the user asked to stop


class RunStopped(RuntimeError):
    pass


def _check_stop(job_id: str) -> None:
    if job_id in _STOP:
        raise RunStopped("Stopped")


@router.post("/{job_id}/stop")
def stop_run(job_id: str):
    """Stop a run between tiles: it ends as interrupted, its partial results are not kept."""
    job = get_store().get(job_id, KIND)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    if job.get("status") in ("completed", "error", "interrupted"):
        return {"job_id": job_id, "status": job["status"]}
    _STOP.add(job_id)
    get_store().update(job_id, stopping=True)
    return {"job_id": job_id, "status": "stopping"}


def plain_error(exc: Exception) -> str:
    """What went wrong, in words the user can act on."""
    text = str(exc)
    if isinstance(exc, MemoryError) or "Unable to allocate" in text or "bad allocation" in text:
        return ("The computer ran out of memory, likely because training or another run was using it. "
                "Let that finish, then Run again")
    return text


def _count_aoi_tiles(path: str, aoi, tile: int, overlap: float) -> int:
    """Tiles of the area's window that touch the area: the ones iter_tiles() reads."""
    import rasterio

    from app.engine.raster_io import _window_grid
    wc, wr, ww, wh = aoi.window
    with rasterio.open(path) as ds:
        return sum(1 for c, r, w, h in _window_grid(ww, wh, tile, overlap)
                   if aoi.tile_intersects(ds.transform, c + wc, r + wr, w, h))


INDEX_MODELS = {"vegetation_index"}
FOOTPRINT_MODELS = {"footprints_microsoft", "footprints_osm", "footprints_overture"}


def _run_footprints_job(job_id: str, req: PredictRequest) -> None:
    """Open building footprints over the box (an image's extent or a drawn area): downloaded, not detected."""
    from app.api.footprints import cache_dir
    from app.engine.footprints import run_footprints

    jobs = get_store()
    within = None
    if req.image_id:                                   # only where the image has pixels
        e = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
        try:
            from app.engine.clip import valid_footprint_wgs84
            within = valid_footprint_wgs84(e["path"]) if e else None
        except Exception:  # noqa: BLE001 - no footprint: the box
            within = None
    result = run_footprints(req.model_id, req.bbox, settings.RESULTS_DIR / job_id, cache_dir(),
                            progress=lambda d, t: jobs.update(job_id, tiles_processed=d, tiles_total=t), within=within)
    jobs.update(job_id, status="completed", result=result, eta_seconds=0)
    record_run(settings.DATA_DIR, req.model_id, status="completed", tiles_processed=1,
               detection_count=result["final_detection_count"], duration_seconds=result["duration_seconds"], device="none")


def _start_footprints(req: PredictRequest, background_tasks: BackgroundTasks, request: Request) -> dict:
    import uuid as _uuid

    from app.api.footprints import image_bbox
    from app.engine.footprints import FootprintError, bbox_km2, check_bbox

    name = "Area"
    if req.image_id:
        from app.core.auth import can_see_any
        e = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
        if e is None or not can_see_any(request, e.get("owners")):
            raise HTTPException(status_code=404, detail="Unknown image")
        if not e.get("bounds_wgs84"):
            raise HTTPException(status_code=409, detail="This image has no coordinates yet")
        bbox, name = image_bbox(e), _display_name(e["path"])
    elif req.bbox:
        bbox = req.bbox
    else:
        raise HTTPException(status_code=400, detail="Give an image or draw an area")
    try:
        bbox = check_bbox(bbox)
    except FootprintError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    job_id = str(_uuid.uuid4())
    area = bbox_km2(bbox)
    get_store().create(
        KIND, job_id=job_id, model_id=req.model_id, image_id=req.image_id, model_version=None,
        image_name=name, tiles_processed=0, has_aoi=not req.image_id, area_km2=round(area, 2), bbox=bbox,
        credits_charged=0,
    )
    background_tasks.add_task(_run_job, job_id, req.model_copy(update={"bbox": bbox}))
    return {"job_id": job_id, "status": "queued", "bbox": bbox}


def _run_index_job(job_id: str, req: PredictRequest) -> None:
    """Spectral-index analyses: whole-window raster maths, not tiled detection."""
    from app.engine.vegetation import run_vegetation

    jobs = get_store()
    aoi = None
    if req.aoi:
        from app.engine.aoi import prepare_aoi
        aoi = prepare_aoi(req.image_path, req.aoi)
        jobs.update(job_id, aoi_area_m2=aoi.area_m2)

    def progress(done, total):
        jobs.update(job_id, tiles_processed=done, tiles_total=total)

    result = run_vegetation(
        req.image_path, settings.RESULTS_DIR / job_id, req.model_id, aoi=aoi,
        threshold=req.index_threshold, index_bands=req.index_bands, progress_cb=progress,
    )
    jobs.update(job_id, status="completed", result=result)
    record_run(
        settings.DATA_DIR, req.model_id, status="completed", tiles_processed=1,
        detection_count=result["final_detection_count"], duration_seconds=result["duration_seconds"], device="cpu",
    )


def _run_segmentation_job(job_id: str, req: PredictRequest, pack) -> None:
    from app.engine.segmentation_run import run_segmentation
    from app.models.packs import pack_path

    jobs = get_store()
    aoi = None
    if req.aoi:
        from app.engine.aoi import prepare_aoi
        aoi = prepare_aoi(req.image_path, req.aoi)
        jobs.update(job_id, aoi_area_m2=aoi.area_m2)

    def progress(done, total):
        _check_stop(job_id)
        jobs.update(job_id, tiles_processed=done, tiles_total=total)

    meta = get_metadata(req.model_id)
    result = run_segmentation(
        req.image_path, settings.RESULTS_DIR / job_id, req.model_id, str(pack_path(pack)),
        class_names=meta.class_names, aoi=aoi, rgb_bands=req.rgb_bands, progress_cb=progress,
    )
    jobs.update(job_id, status="completed", result=result)
    record_run(settings.DATA_DIR, req.model_id, status="completed", tiles_processed=result["tiles_processed"],
               detection_count=result["final_detection_count"], duration_seconds=result["duration_seconds"], device="cpu")


def _display_name(path: str) -> str:
    # Uploads are stored as "<uuid>_<original name>"; show the original.
    return re.sub(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_", "", Path(path).name)


def _resolve_image_path(req: PredictRequest) -> str:
    if req.image_id:
        entry = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"No library image with id '{req.image_id}'.")
        return str(confine_path(entry["path"], field="image_id", must_exist=True))
    if req.image_path:
        return str(confine_path(req.image_path, field="image_path", must_exist=True))
    raise HTTPException(status_code=400, detail="Provide image_id (preferred) or image_path.")


class EstimateRequest(BaseModel):
    image_id: str
    model_id: str
    aoi: dict | None = None


def run_area_km2(image_path: str, entry: dict | None, aoi) -> float | None:
    """The ground area a Run covers: the AOI, else the image's valid pixels."""
    try:
        from app.engine.raster_io import raster_crs_and_size
        if aoi:
            from app.engine.aoi import prepare_aoi
            return prepare_aoi(image_path, aoi).area_m2 / 1e6
        health = (entry or {}).get("health") or {}
        valid = health.get("valid_fraction")
        valid = 1.0 if valid is None else float(valid)
        gsd = health.get("gsd_m") or (entry or {}).get("gsd_x_m")
        _, width, height = raster_crs_and_size(image_path)
        return width * height * gsd ** 2 * valid / 1e6 if gsd else None
    except Exception:  # noqa: BLE001 - unreadable: the first tier applies
        return None


def _charge(job_id: str, request: Request, area_km2: float | None) -> int:
    """Take a Run's credits before it starts (the owner is never charged). 402 when short."""
    from app.core import auth, billing

    if auth.is_owner(request):
        return 0
    uid = auth.acting_user_id(request)
    if uid is None:
        return 0
    cost = billing.run_cost(area_km2)
    try:
        billing.get_ledger().change(uid, -cost, f"Run · {area_km2:,.1f} km²" if area_km2 else "Run", ref=job_id)
    except billing.InsufficientCredits as e:
        raise HTTPException(status_code=402, detail={"message": str(e), "needed": e.needed, "balance": e.balance})
    return cost


def _refund(job_id: str) -> None:
    job = get_store().get(job_id) or {}
    cost, uid = int(job.get("credits_charged") or 0), job.get("owner_id")
    if cost and uid and not job.get("refunded"):
        from app.core import billing
        billing.get_ledger().change(int(uid), cost, "Refund · Run failed", ref=job_id)
        get_store().update(job_id, refunded=True)


@router.post("/estimate")
def estimate(req: EstimateRequest, request: Request):
    """Area and, once this machine has run the model before, the time a Run will take.

    Same tile count as the job (the model's own tile size, the AOI's tiles);
    empty tiles are left out of the time since they are skipped before the
    model. No earlier run = `seconds: null`: the interface shows the area only.
    """
    from app.core.compute import DeviceOption, resolve_device
    from app.engine.raster_io import count_tiles, raster_crs_and_size
    from app.engine.speed import seconds_per_tile
    from app.models.factory import build_model

    entry = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Unknown image")
    path = entry["path"]
    health = entry.get("health") or {}
    valid = health.get("valid_fraction")
    valid = 1.0 if valid is None else float(valid)
    gsd = health.get("gsd_m") or entry.get("gsd_x_m")
    _, width, height = raster_crs_and_size(path)
    tile, overlap = settings.DEFAULT_TILE_SIZE, settings.DEFAULT_TILE_OVERLAP
    try:
        model = build_model(req.model_id)
        if hasattr(model, "preferred_tile_size") and gsd:
            tile = model.preferred_tile_size(gsd) or tile
    except Exception:
        pass
    if req.aoi:
        from app.engine.aoi import prepare_aoi
        aoi = prepare_aoi(path, req.aoi, grid=(tile, overlap))
        tiles = _count_aoi_tiles(path, aoi, tile, overlap)
        area_km2 = aoi.area_m2 / 1e6
    else:
        tiles = count_tiles(width, height, tile, overlap)
        area_km2 = width * height * (gsd or 0) ** 2 * valid / 1e6 if gsd else None
    device = resolve_device(DeviceOption.AUTO).resolved
    spt = seconds_per_tile(settings.DATA_DIR, req.model_id, device, tile)
    model_tiles = max(1, round(tiles * valid))
    from app.core import auth, billing
    cost = 0 if auth.is_owner(request) else billing.run_cost(area_km2)
    return {"tiles": tiles, "area_km2": round(area_km2, 2) if area_km2 is not None else None,
            "device": device, "seconds": round(model_tiles * spt) if spt else None, "credits": cost}


def _refuse_no_data(req: PredictRequest) -> None:
    """An all-empty file (typically the scene's cloud mask uploaded by mistake) would
    'complete' with zero detections, which reads like a model failure. Say what it is."""
    entry = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id) if req.image_id else None
    health = (entry or {}).get("health") or {}
    for fnd in health.get("findings", []):
        if fnd.get("code") == "no_data":
            raise HTTPException(status_code=409, detail=f"{fnd['title']}. {fnd.get('fix') or ''}".strip())


def _refuse_wrong_scale(meta, image_path: str) -> None:
    """Drone-only models are refused on imagery far coarser than they were trained on
    (a 4 cm model on a 50 cm satellite scene would see every object as a few pixels)."""
    if meta.supported_image_sources != ["drone"]:
        return
    try:
        from app.engine.segmentation_run import ground_gsd_m
        gsd = ground_gsd_m(image_path)
    except Exception:
        return
    if gsd and gsd > 1.5 * meta.supported_gsd.max_m:
        raise HTTPException(status_code=409, detail=(
            f"'{meta.name}' is a drone model ({meta.supported_gsd.min_m * 100:g}-{meta.supported_gsd.max_m * 100:g} cm per pixel); "
            f"this image is {gsd * 100:.0f} cm per pixel. Use the satellite models for it."))


@router.post("")
def start_prediction(req: PredictRequest, background_tasks: BackgroundTasks, request: Request):
    meta = get_metadata(req.model_id)
    if meta.status == ModelStatus.NOT_INSTALLED:
        raise HTTPException(status_code=409, detail=f"'{meta.name}' is not installed yet. Install its model first.")
    if meta.status == ModelStatus.NOT_PRODUCTION_READY:
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{meta.name}' is not production-ready yet (no validated weights/benchmark). "
                f"Refusing to generate fake detections. Details: {meta.notes}"
            ),
        )
    if req.model_id in FOOTPRINT_MODELS:
        return _start_footprints(req, background_tasks, request)
    if req.image_id:                              # a user runs only on their own images
        from app.core.auth import can_see_any
        e = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id)
        if e is not None and not can_see_any(request, e.get("owners")):
            raise HTTPException(status_code=404, detail="Unknown image")
    req = req.model_copy(update={"image_path": _resolve_image_path(req)})
    try:
        from app.engine.raster_io import raster_crs_and_size
        no_crs = raster_crs_and_size(req.image_path)[0] is None
    except Exception:
        no_crs = False   # unreadable or rasterio missing: the job itself records the error
    if no_crs:
        raise HTTPException(status_code=409, detail=(
            "This image has no coordinate system, so results can't be placed on the map. "
            "Assign one (QGIS: Raster > Projections > Assign Projection) and upload it again."))
    _refuse_no_data(req)
    _refuse_wrong_scale(meta, req.image_path)
    if req.aoi is not None:
        # Fail fast with a clear message instead of a background error.
        try:
            from app.engine.aoi import AoiError, prepare_aoi
            prepare_aoi(req.image_path, req.aoi)
        except ImportError:
            raise HTTPException(status_code=503, detail="AOI needs rasterio, shapely and pyproj installed.")
        except AoiError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    try:                                            # the version that runs, shown with the result
        model_version = get_metadata(req.model_id).version
    except KeyError:
        model_version = None
    import uuid as _uuid
    job_id = str(_uuid.uuid4())
    entry = find_entry_by_image_id(settings.UPLOAD_DIR, req.image_id) if req.image_id else None
    area = run_area_km2(req.image_path, entry, req.aoi)
    cost = _charge(job_id, request, area)           # 402 before anything is created
    get_store().create(
        KIND, job_id=job_id, model_id=req.model_id, image_id=req.image_id, model_version=model_version,
        image_name=_display_name(req.image_path), tiles_processed=0, has_aoi=req.aoi is not None,
        area_km2=round(area, 2) if area else None, credits_charged=cost,
    )
    background_tasks.add_task(_run_job, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@router.get("/{job_id}")
def job_status(job_id: str, request: Request):
    from app.core.auth import can_see
    job = get_store().get(job_id, KIND)
    if job is None or not can_see(request, job.get("owner_id")):
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job


# ------------------------------------------------------------------ accuracy
ACCURACY_KIND = "accuracy"


class AccuracyRequest(BaseModel):
    image_id: str
    model_id: str
    iou: float = 0.5
    confidence_threshold: float | None = None


def _run_accuracy(job_id: str, pred_id: str, req: PredictRequest, iou: float):
    """Run the model inside the accuracy areas, then score it against the labels there."""
    import json as _json

    from app.annotations import store
    from app.engine import accuracy

    jobs = get_store()
    jobs.update(job_id, status="processing", predict_job_id=pred_id)
    _run_job(pred_id, req)
    pj = jobs.get(pred_id, KIND) or {}
    if pj.get("status") != "completed":
        jobs.update(job_id, status="error", error=pj.get("error") or "The model run did not complete.")
        return
    try:
        gj = _json.loads((settings.RESULTS_DIR / pred_id / f"{req.model_id}.geojson").read_text(encoding="utf-8"))
        anns = store.load_annotations(req.image_path)
        meta = get_metadata(req.model_id)
        res = accuracy.evaluate(gj, anns, store.areas(anns, store.CHECK_AREA), list(meta.class_names.values()), iou)
        record = {"checked_at": accuracy.now(), "image_id": req.image_id, "image_name": _display_name(req.image_path),
                  "iou": iou, "areas": len(store.areas(anns, store.CHECK_AREA)), **res}
        accuracy.save_check(settings.DATA_DIR, req.model_id, record)
        jobs.update(job_id, status="completed", result=record)
    except Exception as exc:
        jobs.update(job_id, status="error", error=str(exc))


@router.post("/accuracy")
def start_accuracy(req: AccuracyRequest, background_tasks: BackgroundTasks):
    """Score a model on the accuracy areas drawn on one image."""
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    from app.annotations import store
    from app.engine.accuracy import _poly

    meta = get_metadata(req.model_id)
    if meta.status in (ModelStatus.NOT_INSTALLED, ModelStatus.NOT_PRODUCTION_READY):
        raise HTTPException(status_code=409, detail=f"'{meta.name}' can't run yet.")
    pr = PredictRequest(image_id=req.image_id, model_id=req.model_id, confidence_threshold=req.confidence_threshold)
    pr = pr.model_copy(update={"image_path": _resolve_image_path(pr)})
    anns = store.load_annotations(pr.image_path)
    areas = store.areas(anns, store.CHECK_AREA)
    if not areas:
        raise HTTPException(status_code=409, detail="Draw an accuracy area and label every object inside it first.")
    if not [a for a in anns if not store.is_area(a)]:
        raise HTTPException(status_code=409, detail="The accuracy areas have no labelled objects yet.")
    _refuse_wrong_scale(meta, pr.image_path)
    zone = unary_union([_poly(a["points_lonlat"]) for a in areas])
    pr = pr.model_copy(update={"aoi": {"type": "Feature", "properties": {}, "geometry": mapping(zone)}})
    jobs = get_store()
    pred_id = jobs.create(KIND, model_id=req.model_id, image_id=req.image_id, image_name=_display_name(pr.image_path),
                          tiles_processed=0, has_aoi=True, purpose="accuracy")
    job_id = jobs.create(ACCURACY_KIND, model_id=req.model_id, image_id=req.image_id)
    background_tasks.add_task(_run_accuracy, job_id, pred_id, pr, req.iou)
    return {"job_id": job_id, "predict_job_id": pred_id, "status": "queued"}


@router.get("/accuracy/{job_id}")
def accuracy_status(job_id: str):
    job = get_store().get(job_id, ACCURACY_KIND)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job

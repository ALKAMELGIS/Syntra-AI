"""Job history across every kind of background job (app.core.jobs).

GET /api/jobs?kind=predict&limit=20  -> newest first
GET /api/jobs/{job_id}               -> one job of any kind
POST /api/jobs/{job_id}/hide         -> not restored any more (files kept)
POST /api/jobs/{job_id}/unhide       -> restored again

Lets the dashboard restore what was running or finished after a page
reload or a server restart, instead of forgetting every job id it held in
memory.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.core.auth import can_see

from app.core.jobs import get_store

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

_KINDS = {"predict", "dataset_export", "train", "environment", "model_install", "accuracy", "optimize", "dataset_push", "segment_install", "refine", "model_push", "footprint_samples"}


@router.get("")
def list_jobs(
    request: Request,
    kind: str | None = Query(default=None, description="predict | dataset_export | train | environment"),
    status: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    image_id: str | None = Query(default=None, description="only jobs run on this image"),
    include_hidden: bool = False,
):
    if kind is not None and kind not in _KINDS:
        raise HTTPException(status_code=400, detail=f"Unknown kind '{kind}'. Use one of: {', '.join(sorted(_KINDS))}.")
    jobs = get_store().list(kind, limit=500 if (image_id or not include_hidden) else limit, status=status)
    jobs = [j for j in jobs if (include_hidden or not j.get("hidden")) and (not image_id or j.get("image_id") == image_id)
            and can_see(request, j.get("owner_id"))][:limit]
    for job in jobs:
        # Training/export logs can be long; the list view only needs a summary.
        job.pop("log", None)
        job.pop("history", None)
        job.pop("log_tail", None)
    return jobs


@router.post("/{job_id}/hide")
def hide_job(job_id: str, request: Request):
    """Take a finished run off the map for good (its files stay on disk):
    the dashboard no longer restores it after a reload."""
    store = get_store()
    job = store.get(job_id)
    if job is None or not can_see(request, job.get("owner_id")):
        raise HTTPException(status_code=404, detail="Unknown job_id")
    store.update(job_id, hidden=True)
    return {"job_id": job_id, "hidden": True}


@router.post("/{job_id}/unhide")
def unhide_job(job_id: str, request: Request):
    """Bring a removed run back on the map (its files were kept)."""
    store = get_store()
    job = store.get(job_id)
    if job is None or not can_see(request, job.get("owner_id")):
        raise HTTPException(status_code=404, detail="Unknown job_id")
    store.update(job_id, hidden=False)
    return {"job_id": job_id, "hidden": False}


@router.get("/{job_id}")
def get_job(job_id: str, request: Request):
    job = get_store().get(job_id)
    if job is None or not can_see(request, job.get("owner_id")):
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job

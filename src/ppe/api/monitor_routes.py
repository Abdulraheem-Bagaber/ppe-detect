"""Cameras, stored events, snapshots and metrics.

    GET  /cameras                  status of every configured camera
    POST /cameras/{id}/start       needs X-API-Key
    POST /cameras/{id}/stop        needs X-API-Key
    GET  /events                   stored events; filter by camera, type, time
    GET  /events/{id}/snapshot     the event's JPEG (looked up by id, never by path)
    GET  /metrics                  queue depths, drops, deliveries per output

The service binds to 127.0.0.1 by default; the API key guards the endpoints
that change state, so another local user cannot switch cameras off.
"""

from __future__ import annotations

import hmac
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse

from ppe.core.types import ViolationType

router = APIRouter()

EVENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_EVENTS = 500


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Constant-time check of X-API-Key against PPE_API_KEY."""
    expected: str = request.app.state.api_key
    if not expected:
        raise HTTPException(
            status_code=503, detail="camera control is disabled: set PPE_API_KEY in .env"
        )
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


def _monitor(request: Request) -> Any:
    monitor = request.app.state.monitor
    if monitor is None:
        raise HTTPException(status_code=503, detail="no detector loaded, so no cameras")
    return monitor


def _worker(request: Request, camera_id: str) -> Any:
    worker = _monitor(request).workers.get(camera_id)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"no camera {camera_id!r}")
    return worker


@router.get("/cameras")
def cameras(request: Request) -> list[dict[str, object]]:
    """Every configured camera: online / reconnecting / offline, fps, last frame, events."""
    monitor = request.app.state.monitor
    store = request.app.state.services.store
    statuses = monitor.statuses() if monitor is not None else []
    for status in statuses:
        status["events_total"] = store.count(camera_id=status["id"])
    return statuses


@router.post("/cameras/{camera_id}/start", dependencies=[Depends(require_api_key)])
def start_camera(request: Request, camera_id: str) -> dict[str, object]:
    worker = _worker(request, camera_id)
    started = worker.start()
    return {"id": camera_id, "started": started, "status": worker.state}


@router.post("/cameras/{camera_id}/stop", dependencies=[Depends(require_api_key)])
def stop_camera(request: Request, camera_id: str) -> dict[str, object]:
    worker = _worker(request, camera_id)
    stopped = worker.stop(request.app.state.config.api.shutdown_timeout_s)
    return {"id": camera_id, "stopped": stopped, "status": worker.state}


@router.get("/events")
def events(
    request: Request,
    camera: str | None = None,
    type: Annotated[ViolationType | None, Query()] = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_EVENTS)] = 50,
) -> list[dict[str, object]]:
    """Newest first. ``since``/``until``: ISO 8601 with a timezone, e.g. 2026-11-29T08:00+03:00."""
    for moment in (since, until):
        if moment is not None and moment.tzinfo is None:
            raise HTTPException(status_code=422, detail="since/until need a timezone offset")
    store = request.app.state.services.store
    rows = store.latest(
        limit,
        camera_id=camera,
        type=type.value if type else None,
        since=since,
        until=until,
    )
    return [row.to_json() | {"snapshot_url": _snapshot_url(row)} for row in rows]


def _snapshot_url(row: Any) -> str | None:
    return f"/events/{row.event_id}/snapshot" if row.snapshot_path else None


@router.get("/events/{event_id}/snapshot")
def snapshot(request: Request, event_id: str) -> FileResponse:
    """The event's snapshot, found by looking the id up -- never by a path from the client.

    Even the stored path is checked to lie inside the snapshot folder, so a
    tampered database row cannot be used to read other files either.
    """
    if not EVENT_ID.fullmatch(event_id):
        raise HTTPException(status_code=404, detail="not found")
    row = request.app.state.services.store.get(event_id)
    if row is None or not row.snapshot_path:
        raise HTTPException(status_code=404, detail="not found")
    root = Path(request.app.state.config.storage.snapshot_dir).resolve()
    path = Path(row.snapshot_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".jpg" or not path.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/metrics")
def metrics(request: Request) -> dict[str, object]:
    """Queue depths, dropped items and delivery state per output, plus camera fps."""
    report: dict[str, object] = request.app.state.services.metrics_report()
    monitor = request.app.state.monitor
    report["cameras"] = {
        s["id"]: {"status": s["status"], "fps": s["fps"], "frames_skipped": s["frames_skipped"]}
        for s in (monitor.statuses() if monitor is not None else [])
    }
    return report

"""Cameras, stored events, snapshots and metrics.

    GET  /cameras                  status of every configured camera
    POST /cameras/{id}/start       needs X-API-Key
    POST /cameras/{id}/stop        needs X-API-Key
    GET  /events                   stored events; filter by camera, type, time
    GET  /events/{id}/snapshot     the event's JPEG (looked up by id, never by path)
    GET  /metrics                  queue depths, drops, deliveries per output
    GET  /cameras/{id}/stream      blurred MJPEG preview (reuses the monitor's frames)
    GET  /events/stream            live events, as Server-Sent Events
    GET  /stats                    counts per camera and per type (default: today, local time)
    GET  /dashboard                the page that shows all of the above

The service binds to 127.0.0.1 by default; the API key guards the endpoints
that change state, so another local user cannot switch cameras off.
"""

from __future__ import annotations

import hmac
import json
import queue
import re
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from ppe.core.types import ViolationType
from ppe.storage.events_db import GateDecision

router = APIRouter()

EVENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_EVENTS = 500
STREAM_BOUNDARY = "ppepreview"
SSE_HEARTBEAT_S = 15.0
SSE_POLL_S = 1.0
STREAM_IDLE_RESEND_S = 2.0
NL = "\n"
SSE_END = "\n\n"  # a blank line ends one Server-Sent Event
CRLF = b"\r\n"


def _mjpeg_part(jpeg: bytes) -> bytes:
    """One frame of a multipart/x-mixed-replace stream."""
    head = f"--{STREAM_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
    return head.encode() + jpeg + CRLF


DASHBOARD_HTML = Path(__file__).parent / "static" / "dashboard.html"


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


# --- dashboard ------------------------------------------------------------


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Plain HTML and JS: no build step, nothing fetched from the internet."""
    return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))


@router.get("/cameras/{camera_id}/stream")
def camera_stream(
    request: Request,
    camera_id: str,
    frames: Annotated[int, Query(ge=0, description="Stop after N frames; 0 = forever.")] = 0,
) -> StreamingResponse:
    """MJPEG preview: the monitor's newest frame, blurred and boxed, downscaled.

    Never runs detection: it reuses the result the camera thread already has.
    """
    worker = _worker(request, camera_id)
    interval = 1.0 / request.app.state.config.dashboard.stream_fps

    closing = request.app.state.closing

    def parts() -> Iterator[bytes]:
        sent, last, part, last_sent_at = 0, None, b"", time.monotonic()
        while (frames == 0 or sent < frames) and not closing.is_set():
            latest = worker.latest
            if latest is not None and latest is not last:
                jpeg = worker.preview.jpeg(latest)
                if jpeg is not None:
                    last, part = latest, _mjpeg_part(jpeg)
                    sent += 1
                    last_sent_at = time.monotonic()
                    yield part
            elif time.monotonic() - last_sent_at > STREAM_IDLE_RESEND_S:
                # Camera stopped or stalled: resend the last frame now and then.
                # A generator only learns the browser has gone when it sends,
                # so without this a stream of a stopped camera would loop forever.
                last_sent_at = time.monotonic()
                yield part
            time.sleep(interval)

    return StreamingResponse(
        parts(),
        media_type=f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/events/stream")
def event_stream(
    request: Request,
    camera: str | None = None,
    type: Annotated[ViolationType | None, Query()] = None,
    limit: Annotated[int, Query(ge=0, description="Stop after N events; 0 = forever.")] = 0,
    gates: Annotated[bool, Query(description="Also send gate decisions (event: gate).")] = True,
) -> StreamingResponse:
    """New events as Server-Sent Events, as they are stored.

    Each message is ``event: violation`` with the event JSON (plus
    ``snapshot_url``) as data and the event id as ``id``. A comment line is
    sent every 15 s so proxies keep the connection open.
    """
    broadcaster = request.app.state.services.broadcaster
    inbox = broadcaster.subscribe()

    closing = request.app.state.closing

    def messages() -> Iterator[str]:
        sent = 0
        quiet_since = time.monotonic()
        try:
            yield "retry: 3000" + SSE_END
            while (limit == 0 or sent < limit) and not closing.is_set():
                # Short waits, so the app shutting down ends this within a second
                # instead of leaving a thread blocked for the whole heartbeat.
                try:
                    event = inbox.get(timeout=min(SSE_POLL_S, SSE_HEARTBEAT_S))
                except queue.Empty:
                    if time.monotonic() - quiet_since >= SSE_HEARTBEAT_S:
                        quiet_since = time.monotonic()
                        yield ": keep-alive" + SSE_END
                    continue
                quiet_since = time.monotonic()
                if camera is not None and event.camera_id != camera:
                    continue
                if isinstance(event, GateDecision):
                    # Gate decisions share the stream as `event: gate`; a
                    # violation-type filter does not apply to them.
                    if not gates:
                        continue
                    url = f"/gates/decisions/{event.decision_id}/snapshot"
                    data = json.dumps(
                        event.to_json() | {"snapshot_url": url if event.snapshot_path else None}
                    )
                    yield f"id: {event.decision_id}{NL}event: gate{NL}data: {data}{SSE_END}"
                    sent += 1
                    continue
                if type is not None and event.type != type.value:
                    continue
                payload = json.dumps(event.to_json() | {"snapshot_url": _snapshot_url(event)})
                yield f"id: {event.event_id}{NL}event: violation{NL}data: {payload}{SSE_END}"
                sent += 1
        finally:
            broadcaster.unsubscribe(inbox)

    return StreamingResponse(
        messages(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/stats")
def stats(
    request: Request, since: datetime | None = None, until: datetime | None = None
) -> dict[str, object]:
    """Counts per camera and per type. Without ``since``: from local midnight today."""
    for moment in (since, until):
        if moment is not None and moment.tzinfo is None:
            raise HTTPException(status_code=422, detail="since/until need a timezone offset")
    local = timezone(timedelta(hours=request.app.state.config.dashboard.utc_offset_hours))
    if since is None:
        since = datetime.now(local).replace(hour=0, minute=0, second=0, microsecond=0)
    store = request.app.state.services.store
    return {
        "since": since.isoformat(),
        "until": until.isoformat() if until else None,
        "total": store.count(since=since, until=until),
        "by_camera": store.counts_by("camera_id", since=since, until=until),
        "by_type": store.counts_by("type", since=since, until=until),
    }

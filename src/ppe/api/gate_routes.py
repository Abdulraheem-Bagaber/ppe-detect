"""The mock access gate.

    GET  /gates                                  each gate: camera status, door state, checking?
    POST /gates/{id}/swipe                       mock badge swipe -> waits for OPEN / DENY
    GET  /gates/decisions                        recent decisions, newest first
    GET  /gates/decisions/{decision_id}/snapshot the blurred frame the decision was made on

A swipe can open a door, so it needs the API key like camera control does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse

from ppe.api.monitor_routes import EVENT_ID, require_api_key
from ppe.gate.service import GateBusyError
from ppe.storage.events_db import GateDecision

router = APIRouter()


def _gates(request: Request) -> Any:
    service = request.app.state.gates
    if service is None:
        raise HTTPException(status_code=503, detail="no detector loaded, so no gate checks")
    return service


@router.get("/gates")
def gates(request: Request) -> list[dict[str, object]]:
    service = request.app.state.gates
    return service.status() if service is not None else []


@router.post("/gates/{gate_id}/swipe", dependencies=[Depends(require_api_key)])
def swipe(
    request: Request,
    gate_id: str,
    badge_id: Annotated[str | None, Body(embed=True, max_length=64)] = None,
) -> dict[str, object]:
    """Simulate a badge swipe. Blocks until the decision (at most ~6 s), then returns it."""
    service = _gates(request)
    if gate_id not in service.gates:
        raise HTTPException(status_code=404, detail=f"no gate {gate_id!r}")
    try:
        decision: GateDecision = service.swipe(gate_id, badge_id)
    except GateBusyError as exc:
        raise HTTPException(
            status_code=409, detail=f"a check is already running at {gate_id}"
        ) from exc
    return decision.to_json() | {"snapshot_url": _snapshot_url(decision)}


@router.get("/gates/decisions")
def decisions(
    request: Request,
    gate: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> list[dict[str, object]]:
    store = request.app.state.services.store
    return [d.to_json() | {"snapshot_url": _snapshot_url(d)} for d in store.decisions(limit, gate)]


@router.get("/gates/decisions/{decision_id}/snapshot")
def decision_snapshot(request: Request, decision_id: str) -> FileResponse:
    """Looked up by id, confined to the snapshot folder -- never a path from the client."""
    if not EVENT_ID.fullmatch(decision_id):
        raise HTTPException(status_code=404, detail="not found")
    decision = request.app.state.services.store.get_decision(decision_id)
    if decision is None or not decision.snapshot_path:
        raise HTTPException(status_code=404, detail="not found")
    root = Path(request.app.state.config.storage.snapshot_dir).resolve()
    path = Path(decision.snapshot_path).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".jpg" or not path.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(path, media_type="image/jpeg")


def _snapshot_url(decision: Any) -> str | None:
    return f"/gates/decisions/{decision.decision_id}/snapshot" if decision.snapshot_path else None

"""A mock door controller: a separate little service with one door.

    uvicorn ppe.gate.controller:create_gate_app --factory --port 8002
    .\\make.ps1 gate

State is ``locked`` or ``open``. It accepts one thing, a signed OPEN
command, and answers with an ack. It refuses, in this order:

    401  missing or wrong signature (not from us, or altered)
    400  not for this gate, or not an OPEN
    409  expired (older than its expires_at)
    409  replayed (this decision_id was already used)

After opening it relocks itself after ``relock_s`` (3 s). Fail-secure by
construction: it only ever opens in response to a valid command, and it
always returns to locked on its own.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from ppe.config import load_config
from ppe.config.schema import GateControllerConfig
from ppe.config.secrets import load_env_file
from ppe.gate.protocol import OPEN, SECRET_ENV, SIGNATURE_HEADER, GateCommand, verify_signature

SEEN_KEEP_S = 600  # remember used decision ids this long (commands live 2 s)
HISTORY = 20


class Door:
    """The door's state. The clock is injectable so tests need not wait."""

    def __init__(
        self,
        gate_id: str,
        relock_s: float,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.gate_id = gate_id
        self.relock_s = relock_s
        self.clock = clock
        # Re-entrant: _log takes it too, including from inside command().
        self._lock = threading.RLock()
        self._open_until: datetime | None = None
        self._seen: dict[str, datetime] = {}
        self.history: list[dict[str, object]] = []

    @property
    def state(self) -> str:
        with self._lock:
            return self._state(self.clock())

    def _state(self, now: datetime) -> str:
        return "open" if self._open_until is not None and now < self._open_until else "locked"

    def command(self, body: bytes, signature: str | None, secret: str) -> dict[str, object]:
        """Validate and apply one command. Raises HTTPException with the refusal reason."""
        if not verify_signature(body, signature, secret):
            self._log(None, "rejected", "bad signature")
            raise HTTPException(status_code=401, detail="bad signature")
        try:
            command = GateCommand.parse(body)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"malformed command: {exc}") from exc
        if command.gate_id != self.gate_id:
            self._log(command, "rejected", "wrong gate")
            raise HTTPException(
                status_code=400, detail=f"this is {self.gate_id}, not {command.gate_id}"
            )
        if command.action != OPEN:
            raise HTTPException(status_code=400, detail=f"unknown action {command.action!r}")

        with self._lock:
            now = self.clock()
            self._seen = {
                k: t for k, t in self._seen.items() if (now - t).total_seconds() < SEEN_KEEP_S
            }
            if command.expired(now):
                self._log(command, "rejected", "expired")
                raise HTTPException(status_code=409, detail="expired")
            if command.decision_id in self._seen:
                self._log(command, "rejected", "replayed")
                raise HTTPException(status_code=409, detail="replayed")
            self._seen[command.decision_id] = now
            self._open_until = now + timedelta(seconds=self.relock_s)
            self._log(command, "opened", None)
            return {
                "ack": True,
                "decision_id": command.decision_id,
                "gate_id": self.gate_id,
                "state": "open",
                "relocks_at": self._open_until.isoformat(),
            }

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            now = self.clock()
            return {
                "gate_id": self.gate_id,
                "state": self._state(now),
                "relocks_at": self._open_until.isoformat()
                if self._open_until and now < self._open_until
                else None,
                "history": list(self.history),
            }

    def _log(self, command: GateCommand | None, outcome: str, reason: str | None) -> None:
        entry: dict[str, object] = {
            "at": self.clock().isoformat(),
            "decision_id": command.decision_id if command else None,
            "outcome": outcome,
            "reason": reason,
        }
        with self._lock:
            self.history.insert(0, entry)
            del self.history[HISTORY:]


def create_gate_app(
    config: GateControllerConfig | None = None,
    secret: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    if config is None or secret is None:
        load_env_file()
    settings = config if config is not None else load_config().gate_controller
    key = secret if secret is not None else os.environ.get(SECRET_ENV, "")
    if not key:
        msg = f"the gate controller needs {SECRET_ENV} (in .env) to check command signatures"
        raise RuntimeError(msg)
    door = Door(settings.gate_id, settings.relock_s, clock or (lambda: datetime.now(UTC)))

    app = FastAPI(title="mock gate controller", description=__doc__)
    app.state.door = door

    @app.get("/state")
    def state() -> dict[str, object]:
        return door.snapshot()

    @app.post("/command")
    async def command(request: Request) -> dict[str, Any]:
        body = await request.body()
        return door.command(body, request.headers.get(SIGNATURE_HEADER), key)

    return app

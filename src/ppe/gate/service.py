"""A badge swipe, from start to decision.

    swipe --> camera online? --> watch the gate zone, frame by frame
              |                  |  2+ people             -> DENY at once (tailgating)
              |                  |  camera drops          -> DENY
              |                  |  checks hold for 1 s   -> send ONE signed OPEN (2 s TTL)
              |                  |                             ack     -> OPEN
              |                  |                             no ack  -> DENY
              |                  |  nothing by 5 s        -> DENY (with the last reason)
              no                 v
              DENY        stored with a blurred snapshot, pushed to the dashboard

Fail-secure throughout: every path that is not a confirmed, acknowledged
OPEN ends in DENY with a reason, and the door stays locked. An OPEN is never
retried -- once its 2 s are up, the person it was for may have walked away.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

from ppe.config.schema import AppConfig, GateConfig
from ppe.core.types import Frame
from ppe.gate.check import FrameVerdict, HoldTimer, judge_frame
from ppe.gate.protocol import SECRET_ENV, SIGNATURE_HEADER, GateCommand, sign
from ppe.pipeline.runner import FrameResult
from ppe.storage.events_db import EventStore, GateDecision, to_utc_iso
from ppe.storage.snapshots import gate_snapshot_path, save_annotated

log = logging.getLogger("ppe.gate")

WAIT_STEP_S = 0.05
STATE_TIMEOUT_S = 0.5


class GateBusyError(Exception):
    """A check is already running at this gate."""


@dataclass
class _Check:
    """What one running check has seen so far. Written by the camera thread."""

    hold: HoldTimer
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    outcome: str | None = None  # "open" | "deny"
    reason: str = "no frames from the camera"
    frame: tuple[Frame, FrameResult] | None = None
    verdict: FrameVerdict | None = None

    def settle(self, outcome: str, reason: str) -> None:
        """Decide once. Whichever thread gets here first wins; later calls do nothing."""
        with self.lock:
            if self.outcome is None:
                self.outcome, self.reason = outcome, reason
            self.done.set()


class GateService:
    def __init__(
        self,
        config: AppConfig,
        store: EventStore,
        monitor: Any,
        publish: Callable[[GateDecision], None] | None = None,
        client: httpx.Client | None = None,
        secret: str | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.monitor = monitor
        self.publish = publish
        self.gates = {gate.id: gate for gate in config.gates}
        self._busy = {gate_id: threading.Lock() for gate_id in self.gates}
        self._client = client or httpx.Client()
        self._secret = secret if secret is not None else os.environ.get(SECRET_ENV, "")

    # --- the swipe -----------------------------------------------------------

    def swipe(self, gate_id: str, badge_id: str | None = None) -> GateDecision:
        gate = self.gates[gate_id]
        busy = self._busy[gate_id]
        if not busy.acquire(blocking=False):
            raise GateBusyError(gate_id)
        try:
            return self._decide(gate, badge_id)
        finally:
            busy.release()

    def _decide(self, gate: GateConfig, badge_id: str | None) -> GateDecision:
        policy = self.config.gate_policy
        decision_id = uuid.uuid4().hex
        swiped_at = datetime.now(UTC)
        started = time.monotonic()
        worker = self.monitor.workers.get(gate.camera_id) if self.monitor else None

        def finish(decision: str, reason: str, check: _Check | None = None) -> GateDecision:
            return self._record(
                gate, decision_id, badge_id, decision, reason, swiped_at, started, check
            )

        if worker is None:
            return finish("DENY", f"camera {gate.camera_id} is not available")
        if worker.state != "online":
            return finish("DENY", f"camera {gate.camera_id} is {worker.state}")
        if not self._secret:
            return finish("DENY", f"gate secret not configured ({SECRET_ENV})")

        check = _Check(hold=HoldTimer(policy.hold_s))
        min_person = self.config.association.min_person_confidence

        def on_frame(frame: Frame, result: FrameResult) -> None:  # camera thread
            if check.done.is_set():
                return
            height, width = frame.shape[:2]
            verdict = judge_frame(
                result.assessments, gate.zone, (width, height), policy, min_person
            )
            with check.lock:
                if check.outcome is not None:
                    return
                check.frame, check.verdict = (frame, result), verdict
                if not verdict.ok:
                    check.reason = verdict.reason
            if verdict.people > 1:
                check.settle("deny", verdict.reason)
            elif check.hold.feed(verdict, result.timestamp_s):
                check.settle("open", f"helmet and vest confirmed for {policy.hold_s:.1f} s")

        worker.add_listener(on_frame)
        try:
            deadline = started + policy.decision_timeout_s
            while not check.done.wait(WAIT_STEP_S):
                if worker.state != "online":
                    check.settle(
                        "deny", f"camera {gate.camera_id} went {worker.state} during the check"
                    )
                elif time.monotonic() >= deadline:
                    timeout = policy.decision_timeout_s
                    check.settle("deny", f"no decision within {timeout:.0f} s: {check.reason}")
        finally:
            worker.remove_listener(on_frame)
            check.settle("deny", check.reason)  # no-op if decided; a late frame changes nothing

        if check.outcome != "open":
            return finish("DENY", check.reason, check)
        acked, detail = self._send_open(gate, decision_id)
        if not acked:
            return finish("DENY", f"gate did not acknowledge: {detail}", check)
        return finish("OPEN", f"{check.reason}; gate acknowledged", check)

    def _send_open(self, gate: GateConfig, decision_id: str) -> tuple[bool, str]:
        """One signed OPEN, never retried. (acked, detail)."""
        policy = self.config.gate_policy
        command = GateCommand.open(decision_id, gate.id, policy.command_ttl_s)
        body = command.body()
        try:
            response = self._client.post(
                f"{gate.controller_url}/command",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    SIGNATURE_HEADER: sign(body, self._secret),
                },
                timeout=min(policy.ack_timeout_s, policy.command_ttl_s),
            )
        except httpx.HTTPError as exc:
            return False, f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        if response.status_code != 200:
            return False, f"HTTP {response.status_code} {response.text[:200]}"
        ack = response.json()
        if ack.get("ack") is not True or ack.get("decision_id") != decision_id:
            return False, f"unexpected reply {ack}"
        return True, "ok"

    # --- recording -------------------------------------------------------------

    def _record(
        self,
        gate: GateConfig,
        decision_id: str,
        badge_id: str | None,
        decision: str,
        reason: str,
        swiped_at: datetime,
        started: float,
        check: _Check | None,
    ) -> GateDecision:
        decided_at = datetime.now(UTC)
        snapshot = None
        if check is not None and check.frame is not None:
            frame, result = check.frame
            path = gate_snapshot_path(
                self.config.storage.snapshot_dir,
                gate.id,
                decided_at.date().isoformat(),
                decision_id,
            )
            saved = save_annotated(frame, result, path, self.config)
            snapshot = saved.as_posix() if saved else None
        verdict = check.verdict if check else None
        record = GateDecision(
            decision_id=decision_id,
            gate_id=gate.id,
            camera_id=gate.camera_id,
            badge_id=badge_id,
            decision=decision,
            reason=reason,
            swiped_at=to_utc_iso(swiped_at),
            decided_at=to_utc_iso(decided_at),
            duration_ms=round((time.monotonic() - started) * 1000),
            snapshot_path=snapshot,
            person_conf=_round(verdict.person_conf) if verdict else None,
            helmet_conf=_round(verdict.helmet_conf) if verdict else None,
            vest_conf=_round(verdict.vest_conf) if verdict else None,
        )
        self.store.add_decision(record)
        log.info("gate %s: %s (%s) in %d ms", gate.id, decision, reason, record.duration_ms)
        if self.publish is not None:
            self.publish(record)
        return record

    # --- reporting -------------------------------------------------------------

    def controller_state(self, gate: GateConfig) -> dict[str, object]:
        """The controller's own view of the door, or 'unreachable'."""
        try:
            response = self._client.get(f"{gate.controller_url}/state", timeout=STATE_TIMEOUT_S)
            response.raise_for_status()
            state: dict[str, object] = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            return {"state": "unreachable", "error": type(exc).__name__}
        return state

    def status(self) -> list[dict[str, object]]:
        result = []
        for gate in self.gates.values():
            worker = self.monitor.workers.get(gate.camera_id) if self.monitor else None
            result.append(
                {
                    "id": gate.id,
                    "camera_id": gate.camera_id,
                    "camera_status": worker.state if worker else "unavailable",
                    "checking": self._busy[gate.id].locked(),
                    "controller": self.controller_state(gate),
                }
            )
        return result

    def close(self) -> None:
        self._client.close()


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)

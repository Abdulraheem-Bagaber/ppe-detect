"""Shared bits for the output tests: a stored event, fast retry config, fake outputs."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from ppe.config.schema import OutputsConfig
from ppe.storage.events_db import EventStore, StoredEvent

FAST_RETRIES = [0.05, 0.1, 0.2, 0.4]  # same shape as 1, 2, 4, 8 s, twenty times faster


def stored_event(n: int = 1, camera_id: str = "gate-1") -> StoredEvent:
    return StoredEvent(
        event_id=f"evt{n:04d}",
        camera_id=camera_id,
        type="no_helmet",
        track_id=n,
        confidence=0.9,
        timestamp="2026-11-29T09:00:00.000+00:00",
        snapshot_path=None,
        missing=("helmet",),
        detected_at="2026-11-29T09:00:00.000+00:00",
    )


def fast_config(**overrides: object) -> OutputsConfig:
    return OutputsConfig(**{"retry_delays_s": FAST_RETRIES, **overrides})  # type: ignore[arg-type]


def store_with(tmp_path: Path, events: list[StoredEvent], outputs: list[str]) -> EventStore:
    store = EventStore(tmp_path / "events.db")
    for event in events:
        store.add(event, outputs=outputs)
    return store


class FakeOutput:
    """Records deliveries; fails according to `fail` (a callable on the attempt number)."""

    def __init__(self, name: str, fail: Callable[[int], bool] = lambda _n: False) -> None:
        self.name = name
        self.fail = fail
        self.attempts = 0
        self.delivered: list[tuple[str, float]] = []
        self.closed = False
        self.lock = threading.Lock()

    def deliver(self, event: StoredEvent) -> None:
        with self.lock:
            self.attempts += 1
            attempt = self.attempts
        if self.fail(attempt):
            raise ConnectionError(f"{self.name} down (attempt {attempt})")
        with self.lock:
            self.delivered.append((event.event_id, time.monotonic()))

    def close(self) -> None:
        self.closed = True


def wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()

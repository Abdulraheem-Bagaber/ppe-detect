"""Thread-safe counters. Read by the logs now and the dashboard later.

Names are dotted strings, e.g. ``outputs.webhook.sent`` or
``storage.queue.dropped``. Deliberately tiny: a dict and a lock.
"""

from __future__ import annotations

import threading


class Metrics:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + amount

    def get(self, name: str) -> int:
        with self._lock:
            return self._counts.get(name, 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))

"""Moves snapshot encoding and the SQLite write off the camera thread.

The camera thread calls :meth:`RecordingWorker.submit` and moves straight on
to the next frame. A background thread does the slow part -- draw, blur and
encode the JPEG, write it, insert the row -- and hands each stored event on
(to the output dispatcher). If the disk is slow and the queue fills up, the
oldest pending event is dropped and counted; the camera never waits.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from ppe.core.metrics import Metrics
from ppe.core.queues import DropOldestQueue
from ppe.core.types import Frame
from ppe.pipeline.runner import FrameResult
from ppe.storage.events_db import StoredEvent
from ppe.storage.recorder import EventRecorder

log = logging.getLogger("ppe.storage")

POLL_S = 0.2

Job = tuple[EventRecorder, Frame, FrameResult, datetime]


class RecordingWorker:
    """One worker shared by every camera and upload; each job says which recorder."""

    def __init__(
        self,
        queue_size: int,
        on_stored: Callable[[StoredEvent], None] | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.on_stored = on_stored
        self.metrics = metrics or Metrics()
        self._queue: DropOldestQueue[Job] = DropOldestQueue(queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ppe-recorder", daemon=True)

    def start(self) -> RecordingWorker:
        self._thread.start()
        return self

    def submit(self, recorder: EventRecorder, frame: Frame, result: FrameResult) -> None:
        """Called on the camera thread. Never blocks, never raises for a full queue."""
        if not result.events:
            return
        # Stamped here, on the camera thread, so latency includes the queue.
        if not self._queue.put((recorder, frame, result, datetime.now(UTC))):
            self.metrics.inc("storage.queue.dropped")
            log.warning("storage queue full: dropped the oldest pending event")

    def _run(self) -> None:
        while True:
            job = self._queue.get(timeout=POLL_S)
            if job is None:
                if self._stop.is_set():
                    return
                continue
            recorder, frame, result, detected_at = job
            try:
                stored = recorder.record(frame, result, detected_at)
            except Exception:
                # A bad row must not kill the worker; the next event still gets stored.
                self.metrics.inc("storage.errors")
                log.exception("failed to store an event")
                continue
            self.metrics.inc("storage.stored", len(stored))
            for event in stored:
                if self.on_stored is not None:
                    self.on_stored(event)

    def stop(self, timeout: float = 30.0) -> None:
        """Finish what is queued, then stop."""
        self._stop.set()
        self._thread.join(timeout)

    @property
    def pending(self) -> int:
        return len(self._queue)

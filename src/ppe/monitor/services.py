"""Everything that happens to an event after it fires, started and stopped as one.

    camera / upload --submit()--> RecordingWorker --> EventStore (+ snapshot)
                                        |
                                        +--> Dispatcher --> webhook / MQTT / Milestone
    RetentionWorker: purges old events at start, then daily.

One instance per process, shared by every camera thread and every upload, so
there is one database writer, one delivery queue and one set of metrics.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime

from ppe.config.schema import AppConfig
from ppe.core.metrics import Metrics
from ppe.core.types import Frame
from ppe.monitor.broadcast import EventBroadcaster
from ppe.outputs import Output, build_outputs
from ppe.outputs.dispatcher import Dispatcher
from ppe.pipeline.runner import FrameResult
from ppe.storage import EventRecorder, EventStore, StoredEvent
from ppe.storage.retention import RetentionWorker
from ppe.storage.worker import RecordingWorker

log = logging.getLogger("ppe.monitor")


class EventServices:
    def __init__(
        self,
        config: AppConfig,
        outputs: Sequence[Output] | None = None,
        on_stored: Callable[[StoredEvent], None] | None = None,
    ) -> None:
        self.config = config
        self.metrics = Metrics()
        self.store = EventStore(config.storage.db_path)
        self.retention = RetentionWorker(
            self.store, config.storage.snapshot_dir, config.storage.retention_days
        )
        chosen = build_outputs(config.outputs) if outputs is None else list(outputs)
        self.dispatcher = Dispatcher(self.store, chosen, config.outputs, self.metrics)
        self._on_stored = on_stored
        self.broadcaster = EventBroadcaster()  # live feed for the dashboard
        self.recording = RecordingWorker(
            config.storage.queue_size, on_stored=self._stored, metrics=self.metrics
        )

    def _stored(self, event: StoredEvent) -> None:
        if self._on_stored is not None:
            self._on_stored(event)
        self.broadcaster.publish(event)
        self.dispatcher.submit(event)

    def start(self) -> EventServices:
        self.retention.start()
        self.dispatcher.start()
        self.recording.start()
        return self

    def recorder(self, camera_id: str, source_started_at: datetime | None = None) -> EventRecorder:
        """A recorder for one source; its events get an outbox row per enabled output."""
        return EventRecorder(
            camera_id,
            self.store,
            self.config,
            source_started_at,
            outputs=self.dispatcher.output_names,
        )

    def submit(self, recorder: EventRecorder, frame: Frame, result: FrameResult) -> None:
        """Hand a frame's events over. Never blocks; a no-op if nothing fired."""
        self.recording.submit(recorder, frame, result)

    def shutdown(self, timeout_s: float) -> bool:
        """Store what is queued, try to deliver it, then stop. True if all was delivered.

        Anything not delivered in time stays `pending` in the outbox and is
        retried at the next start, so a slow shutdown loses nothing.
        """
        self.recording.stop(timeout=timeout_s)
        delivered = self.dispatcher.wait_idle(timeout=timeout_s)
        if not delivered:
            log.warning(
                "outputs still busy after %.0fs; undelivered events stay pending in the outbox",
                timeout_s,
            )
        self.dispatcher.stop()
        self.retention.stop()
        return delivered

    def metrics_report(self) -> dict[str, object]:
        """Queue depths, drops and per-output delivery state, for GET /metrics."""
        counters = self.metrics.snapshot()
        outbox = self.store.outbox_counts_by_output()
        outputs = {
            name: {
                "sent": counters.get(f"outputs.{name}.sent", 0),
                "failed": counters.get(f"outputs.{name}.failed", 0),
                "retries": counters.get(f"outputs.{name}.retries", 0),
                "outbox": outbox.get(name, {}),
            }
            for name in sorted({*self.dispatcher.output_names, *outbox})
        }
        return {
            "storage": {
                "queue_depth": self.recording.pending,
                "dropped": counters.get("storage.queue.dropped", 0),
                "stored": counters.get("storage.stored", 0),
                "errors": counters.get("storage.errors", 0),
            },
            "outputs": {
                "queue_depth": self.dispatcher.queue_depth,
                "dropped": counters.get("outputs.queue.dropped", 0),
                "resumed_after_restart": counters.get("outputs.resumed", 0),
                "by_output": outputs,
            },
        }

"""Turns engine events into stored events: event JSON + snapshot + database row.

Event time is ``source_started_at + event.timestamp_s``:

- for a live camera, ``timestamp_s`` is seconds since the stream started, so
  this is the real time the frame arrived;
- for a video file, ``timestamp_s`` is video time, so the result is "as if the
  video began at ``source_started_at``" -- fully deterministic for a given
  file and start time, which keeps offline evaluation repeatable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from ppe.config.schema import AppConfig
from ppe.core.types import Frame, ViolationEvent
from ppe.pipeline.runner import FrameResult
from ppe.storage.events_db import EventStore, StoredEvent, to_utc_iso
from ppe.storage.snapshots import save_snapshot


class EventRecorder:
    """One per source. Call :meth:`record` with every frame's result."""

    def __init__(
        self,
        camera_id: str,
        store: EventStore,
        config: AppConfig,
        source_started_at: datetime | None = None,
        outputs: Sequence[str] = (),
    ) -> None:
        self.camera_id = camera_id
        # Each stored event gets a pending outbox row for each of these.
        self.outputs = tuple(outputs)
        self.store = store
        self.config = config
        self.source_started_at = source_started_at or datetime.now(UTC)
        if self.source_started_at.tzinfo is None:
            msg = "source_started_at must be timezone-aware"
            raise ValueError(msg)

    def record(
        self, frame: Frame, result: FrameResult, detected_at: datetime | None = None
    ) -> list[StoredEvent]:
        """Store every event that fired on this frame. Returns what was stored.

        ``detected_at`` is the wall-clock moment the engine fired, stamped on
        the camera thread before the event was queued. It is what delivery
        latency is measured from.
        """
        detected = to_utc_iso(detected_at or datetime.now(UTC))
        stored = []
        for event in result.events:
            fired_at = self._at(event.timestamp_s)
            snapshot = save_snapshot(
                frame, result, event, self.camera_id, fired_at.date().isoformat(), self.config
            )
            row = self._to_stored(event, fired_at, snapshot.as_posix() if snapshot else None)
            row = replace(row, detected_at=detected)
            self.store.add(row, outputs=self.outputs)
            stored.append(row)
        return stored

    def _at(self, seconds: float) -> datetime:
        return self.source_started_at + timedelta(seconds=seconds)

    def _to_stored(
        self, event: ViolationEvent, fired_at: datetime, snapshot: str | None
    ) -> StoredEvent:
        box = event.person_box
        started = None if event.started_at_s is None else to_utc_iso(self._at(event.started_at_s))
        return StoredEvent(
            event_id=event.event_id,
            camera_id=self.camera_id,
            type=event.type.value,
            track_id=event.track_id,
            confidence=round(event.mean_person_confidence, 4),
            timestamp=to_utc_iso(fired_at),
            started_at=started,
            snapshot_path=snapshot,
            missing=tuple(sorted(item.value for item in event.missing)),
            zone_id=event.zone_id,
            frame_index=event.frame_index,
            stream_time_s=event.timestamp_s,
            box=(box.x1, box.y1, box.x2, box.y2),
        )

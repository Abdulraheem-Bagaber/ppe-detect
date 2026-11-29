"""Background storage, retention, and the outbox ledger."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ppe.core.metrics import Metrics
from ppe.storage.events_db import EventStore, StoredEvent
from ppe.storage.retention import RetentionWorker, purge
from ppe.storage.worker import RecordingWorker
from tests.outputs.helpers import stored_event, wait_for
from tests.storage.test_recorder import frame_with_event

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


class SlowRecorder:
    """Stands in for EventRecorder: takes `delay_s` per frame, like a slow disk."""

    def __init__(self, delay_s: float = 0.0, fail_first: bool = False) -> None:
        self.delay_s = delay_s
        self.fail_first = fail_first
        self.recorded: list[int] = []

    def record(self, frame: np.ndarray, result: object, detected_at: datetime) -> list[StoredEvent]:
        time.sleep(self.delay_s)
        if self.fail_first and not self.recorded:
            self.recorded.append(-1)
            raise OSError("disk full")
        n = len(self.recorded)
        self.recorded.append(n)
        return [stored_event(n)]


class TestRecordingWorker:
    def test_submit_returns_at_once_even_when_storing_is_slow(self) -> None:
        recorder = SlowRecorder(delay_s=0.5)  # a very slow disk
        worker = RecordingWorker(queue_size=4).start()
        frame, result, _ = frame_with_event()
        started = time.perf_counter()
        for _ in range(20):
            worker.submit(recorder, frame, result)  # type: ignore[arg-type]
        assert time.perf_counter() - started < 0.1  # 20 frames, not 20 x 0.5 s
        worker.stop(timeout=0.1)

    def test_overflow_drops_the_oldest_and_counts_it(self) -> None:
        gate = threading.Event()

        class Blocked(SlowRecorder):
            def record(self, *args: object) -> list[StoredEvent]:
                gate.wait(5)
                return super().record(*args)  # type: ignore[arg-type]

        metrics = Metrics()
        recorder = Blocked()
        worker = RecordingWorker(queue_size=3, metrics=metrics).start()
        frame, result, _ = frame_with_event()
        for _ in range(10):
            worker.submit(recorder, frame, result)  # type: ignore[arg-type]
        # One job is being processed, three are queued, the rest were dropped.
        assert wait_for(lambda: metrics.get("storage.queue.dropped") >= 6)
        gate.set()
        worker.stop()

    def test_frames_without_events_are_not_queued(self) -> None:
        recorder = SlowRecorder()
        worker = RecordingWorker(queue_size=4)
        frame, _, _ = frame_with_event()
        from ppe.pipeline.runner import FrameResult

        worker.submit(
            recorder,  # type: ignore[arg-type]
            frame,
            FrameResult(frame_index=0, timestamp_s=0, detections=[], tracks=[], assessments=[]),
        )
        assert worker.pending == 0

    def test_stored_events_are_handed_on_and_errors_do_not_kill_it(self) -> None:
        handed: list[str] = []
        metrics = Metrics()
        recorder = SlowRecorder(fail_first=True)
        worker = RecordingWorker(
            queue_size=8,
            on_stored=lambda e: handed.append(e.event_id),
            metrics=metrics,  # type: ignore[arg-type]
        ).start()
        frame, result, _ = frame_with_event()
        for _ in range(3):
            worker.submit(recorder, frame, result)  # type: ignore[arg-type]
        worker.stop()
        assert metrics.get("storage.errors") == 1
        assert len(handed) == 2  # the worker carried on after the failure

    def test_latency_is_measured_from_the_camera_thread(self) -> None:
        seen: list[datetime] = []

        class Spy(SlowRecorder):
            def record(
                self, frame: np.ndarray, result: object, detected_at: datetime
            ) -> list[StoredEvent]:
                seen.append(detected_at)
                return []

        recorder = Spy()
        worker = RecordingWorker(queue_size=4).start()
        frame, result, _ = frame_with_event()
        before = datetime.now(UTC)
        worker.submit(recorder, frame, result)  # type: ignore[arg-type]
        worker.stop()
        assert seen and before <= seen[0] <= datetime.now(UTC)


def _event_at(n: int, days_ago: float, snapshot: Path | None) -> StoredEvent:
    moment = NOW - timedelta(days=days_ago)
    return StoredEvent(
        event_id=f"e{n}",
        camera_id="gate-1",
        type="no_vest",
        track_id=n,
        confidence=0.8,
        timestamp=moment.isoformat(),
        snapshot_path=snapshot.as_posix() if snapshot else None,
        missing=("vest",),
    )


def _snapshot(root: Path, name: str, days_ago: float) -> Path:
    path = root / "gate-1" / f"day-{name}" / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"jpeg")
    stamp = (NOW - timedelta(days=days_ago)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


class TestRetention:
    def test_old_events_their_snapshots_and_outbox_rows_go_new_ones_stay(
        self, tmp_path: Path
    ) -> None:
        snaps = tmp_path / "snaps"
        store = EventStore(tmp_path / "events.db")
        old_snap, new_snap = _snapshot(snaps, "old", 45), _snapshot(snaps, "new", 2)
        store.add(_event_at(1, 45, old_snap), outputs=["webhook"])
        store.add(_event_at(2, 2, new_snap), outputs=["webhook"])

        result = purge(store, snaps, retention_days=30, now=NOW)

        assert (result.events, result.files) == (1, 1)
        assert store.get("e1") is None and store.get("e2") is not None
        assert not old_snap.exists() and new_snap.exists()
        assert store.deliveries("e1") == {} and store.deliveries("e2") != {}
        assert not old_snap.parent.exists()  # the emptied day folder is removed

    def test_orphan_snapshots_older_than_the_window_are_swept(self, tmp_path: Path) -> None:
        snaps = tmp_path / "snaps"
        orphan = _snapshot(snaps, "orphan", 40)  # no row points at it
        recent = _snapshot(snaps, "recent", 1)
        result = purge(EventStore(tmp_path / "e.db"), snaps, 30, now=NOW)
        assert result.files == 1 and not orphan.exists() and recent.exists()

    def test_an_already_missing_snapshot_is_fine(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / "e.db")
        store.add(_event_at(1, 45, tmp_path / "gone.jpg"))
        assert purge(store, tmp_path / "snaps", 30, now=NOW).events == 1

    def test_the_worker_purges_at_start_and_then_on_its_interval(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / "e.db")
        store.add(_event_at(1, 400, None))  # a year old, relative to the real clock below
        worker = RetentionWorker(store, tmp_path / "snaps", 30, interval_s=0.05).start()
        try:
            assert wait_for(lambda: store.get("e1") is None, 2)  # at start
            assert wait_for(lambda: worker.runs >= 3, 2)  # and again, and again
        finally:
            worker.stop()

    def test_retention_days_is_in_the_config(self) -> None:
        from ppe.config import load_config

        assert (
            load_config(
                Path(__file__).resolve().parents[2] / "configs/default.yaml"
            ).storage.retention_days
            == 30
        )


class TestOutboxLedger:
    def test_an_event_and_its_outbox_rows_are_written_together(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / "e.db")
        store.add(stored_event(1), outputs=["webhook", "mqtt"])
        assert store.deliveries("evt0001") == {
            "webhook": ("pending", 0, None),
            "mqtt": ("pending", 0, None),
        }
        assert store.pending_deliveries() == [("evt0001", "webhook", 0), ("evt0001", "mqtt", 0)]

    def test_if_the_outbox_insert_fails_the_event_is_not_stored_either(
        self, tmp_path: Path
    ) -> None:
        store = EventStore(tmp_path / "e.db")
        with pytest.raises(sqlite3.IntegrityError):
            store.add(stored_event(1), outputs=["webhook", "webhook"])  # duplicate key
        assert store.get("evt0001") is None

    def test_detected_at_is_added_to_a_database_from_before_it_existed(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "old.db"
        with sqlite3.connect(path) as db:  # the step-3 schema, without detected_at
            db.execute(
                "CREATE TABLE events (event_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, "
                "type TEXT NOT NULL, track_id INTEGER NOT NULL, confidence REAL NOT NULL, "
                "timestamp TEXT NOT NULL, started_at TEXT, snapshot_path TEXT, "
                "missing TEXT NOT NULL, zone_id TEXT, frame_index INTEGER NOT NULL, "
                "stream_time_s REAL NOT NULL, box TEXT NOT NULL)"
            )
        store = EventStore(path)
        store.add(stored_event(1))
        assert store.get("evt0001").detected_at == "2026-11-29T09:00:00.000+00:00"  # type: ignore[union-attr]

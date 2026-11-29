"""EventStore: rows in, the same rows out, and queries that cannot be injected."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ppe.storage.events_db import EventStore, StoredEvent, to_utc_iso

RIYADH = timezone(timedelta(hours=3))
T0 = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


def event(
    n: int,
    camera_id: str = "gate-1",
    type_: str = "no_helmet",
    at: datetime | None = None,
) -> StoredEvent:
    moment = at or T0 + timedelta(minutes=n)
    return StoredEvent(
        event_id=f"e{n:03d}",
        camera_id=camera_id,
        type=type_,
        track_id=n,
        confidence=0.8,
        timestamp=moment.isoformat(),
        started_at=(moment - timedelta(seconds=2)).isoformat(),
        snapshot_path=f"data/events/{camera_id}/x/e{n:03d}.jpg",
        missing=("helmet",),
        frame_index=100 + n,
        stream_time_s=3.5,
        box=(1.0, 2.0, 3.0, 4.0),
    )


@pytest.fixture
def store(tmp_path: Path) -> EventStore:
    return EventStore(tmp_path / "sub" / "events.db")


class TestRoundTrip:
    def test_an_event_comes_back_as_it_went_in(self, store: EventStore) -> None:
        original = event(1)
        store.add(original)
        loaded = store.get("e001")
        assert loaded is not None
        assert loaded.to_json() == {
            **original.to_json(),
            "timestamp": to_utc_iso(original.timestamp),
            "started_at": to_utc_iso(original.started_at or ""),
        }

    def test_the_event_json_has_the_agreed_fields(self) -> None:
        payload = event(1).to_json()
        assert set(payload) >= {
            "event_id",
            "camera_id",
            "type",
            "track_id",
            "confidence",
            "timestamp",
            "snapshot_path",
        }

    def test_unknown_id_is_none(self, store: EventStore) -> None:
        assert store.get("nope") is None

    def test_the_database_folder_is_created(self, tmp_path: Path) -> None:
        EventStore(tmp_path / "a" / "b" / "events.db")
        assert (tmp_path / "a" / "b" / "events.db").is_file()

    def test_the_same_event_cannot_be_stored_twice(self, store: EventStore) -> None:
        store.add(event(1))
        with pytest.raises(sqlite3.IntegrityError):
            store.add(event(1))


class TestTimestamps:
    def test_stored_as_utc_with_milliseconds(self) -> None:
        assert to_utc_iso("2026-11-29T12:00:00+03:00") == "2026-11-29T09:00:00.000+00:00"

    def test_naive_timestamps_are_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            to_utc_iso(datetime(2026, 11, 29, 9, 0))

    def test_a_riyadh_time_range_finds_utc_rows(self, store: EventStore) -> None:
        """09:00-09:10 UTC is 12:00-12:10 in Riyadh. Text comparison must still work."""
        for n in range(20):
            store.add(event(n))
        since = datetime(2026, 11, 29, 12, 0, tzinfo=RIYADH)
        until = datetime(2026, 11, 29, 12, 10, tzinfo=RIYADH)
        assert store.count(since=since, until=until) == 10


class TestQueries:
    @pytest.fixture
    def filled(self, store: EventStore) -> EventStore:
        store.add(event(1, "gate-1", "no_helmet"))
        store.add(event(2, "gate-1", "no_vest"))
        store.add(event(3, "gate-2", "no_helmet"))
        store.add(event(4, "gate-2", "no_ppe"))
        store.add(event(5, "gate-2", "no_helmet"))
        return store

    def test_latest_is_newest_first(self, filled: EventStore) -> None:
        assert [e.event_id for e in filled.latest(3)] == ["e005", "e004", "e003"]

    def test_latest_for_one_camera(self, filled: EventStore) -> None:
        assert [e.event_id for e in filled.latest(10, camera_id="gate-1")] == ["e002", "e001"]

    def test_count_by_type_and_camera(self, filled: EventStore) -> None:
        assert filled.count() == 5
        assert filled.count(type="no_helmet") == 3
        assert filled.count(type="no_helmet", camera_id="gate-2") == 2

    def test_since_is_inclusive_and_until_exclusive(self, filled: EventStore) -> None:
        at_3, at_5 = T0 + timedelta(minutes=3), T0 + timedelta(minutes=5)
        assert filled.count(since=at_3, until=at_5) == 2  # events 3 and 4

    def test_counts_by_camera_and_by_type(self, filled: EventStore) -> None:
        assert filled.counts_by("camera_id") == {"gate-1": 2, "gate-2": 3}
        assert filled.counts_by("type", camera_id="gate-2") == {"no_helmet": 2, "no_ppe": 1}

    def test_grouping_only_by_whitelisted_columns(self, filled: EventStore) -> None:
        with pytest.raises(ValueError, match="can only group by"):
            filled.counts_by("type; DROP TABLE events")
        assert filled.count() == 5

    def test_filter_values_are_parameters_not_sql(self, filled: EventStore) -> None:
        assert filled.count(camera_id="gate-1' OR '1'='1") == 0
        assert filled.count() == 5


def test_concurrent_writers_lose_nothing(store: EventStore) -> None:
    """Step 6 runs one camera thread each; they all write to the same file."""

    def write(camera: str) -> None:
        for n in range(25):
            store.add(replace(event(n, camera_id=camera), event_id=f"{camera}-{n}"))

    threads = [threading.Thread(target=write, args=(f"cam{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.count() == 100

"""Violation events in SQLite.

One table, one row per event. Python's built-in ``sqlite3`` -- no server, no
extra dependency, and the whole history is one file you can open with any
SQLite browser.

Every query here is fixed and parameterised. Nothing builds SQL from strings
supplied by a caller; the only variable parts (which column to group by) are
picked from a whitelist. That matters in step 8, where an LLM chooses which of
these functions to call: it can choose a function and its arguments, never
write SQL.

Thread-safe by construction: each call opens its own short-lived connection,
and WAL mode lets readers (the dashboard) run while a camera thread writes.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id       TEXT PRIMARY KEY,
    camera_id      TEXT NOT NULL,
    type           TEXT NOT NULL,          -- no_helmet | no_vest | no_ppe
    track_id       INTEGER NOT NULL,
    confidence     REAL NOT NULL,          -- mean person confidence over the violation
    timestamp      TEXT NOT NULL,          -- when it was confirmed, ISO 8601 UTC
    started_at     TEXT,                   -- when the violation began, ISO 8601 UTC
    snapshot_path  TEXT,                   -- annotated, faces blurred; NULL if not saved
    missing        TEXT NOT NULL,          -- JSON list, e.g. ["helmet","vest"]
    zone_id        TEXT,
    frame_index    INTEGER NOT NULL,
    stream_time_s  REAL NOT NULL,          -- seconds into the source when it fired
    box            TEXT NOT NULL           -- JSON [x1, y1, x2, y2] in pixels
);
CREATE INDEX IF NOT EXISTS events_by_camera_time ON events (camera_id, timestamp);
CREATE INDEX IF NOT EXISTS events_by_type_time   ON events (type, timestamp);
"""

GROUPABLE = frozenset({"type", "camera_id"})


@dataclass(frozen=True, slots=True)
class StoredEvent:
    """An event as stored, and as sent to other systems (step 4)."""

    event_id: str
    camera_id: str
    type: str
    track_id: int
    confidence: float
    timestamp: str
    snapshot_path: str | None
    missing: tuple[str, ...]
    started_at: str | None = None
    zone_id: str | None = None
    frame_index: int = 0
    stream_time_s: float = 0.0
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def to_json(self) -> dict[str, object]:
        """The wire format: what a webhook or MQTT subscriber receives."""
        data = asdict(self)
        data["missing"] = list(self.missing)
        data["box"] = list(self.box)
        return data


def to_utc_iso(moment: datetime | str) -> str:
    """The one timestamp format in the database: UTC, millisecond precision.

    Timestamps are compared as text, which is only correct if every one has
    the same zone and the same shape. ``2026-11-29T15:00:00+03:00`` (Riyadh)
    and ``...12:00:00.000+00:00`` are the same moment and must sort the same.
    """
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    if moment.tzinfo is None:
        msg = "timestamps must be timezone-aware"
        raise ValueError(msg)
    return moment.astimezone(UTC).isoformat(timespec="milliseconds")


def _iso(moment: datetime | str | None) -> str | None:
    return None if moment is None else to_utc_iso(moment)


class EventStore:
    """Read and write events in one SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    # --- writing ---------------------------------------------------------

    def add(self, event: StoredEvent) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    event.event_id,
                    event.camera_id,
                    event.type,
                    event.track_id,
                    event.confidence,
                    to_utc_iso(event.timestamp),
                    _iso(event.started_at),
                    event.snapshot_path,
                    json.dumps(list(event.missing)),
                    event.zone_id,
                    event.frame_index,
                    event.stream_time_s,
                    json.dumps(list(event.box)),
                ),
            )

    # --- reading ---------------------------------------------------------

    def get(self, event_id: str) -> StoredEvent | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return None if row is None else _from_row(row)

    def latest(self, limit: int = 20, camera_id: str | None = None) -> list[StoredEvent]:
        """Newest first."""
        sql = "SELECT * FROM events"
        args: list[object] = []
        if camera_id is not None:
            sql += " WHERE camera_id = ?"
            args.append(camera_id)
        sql += " ORDER BY timestamp DESC, rowid DESC LIMIT ?"
        args.append(max(0, limit))
        with self._connect() as db:
            return [_from_row(r) for r in db.execute(sql, args)]

    def count(
        self,
        *,
        type: str | None = None,
        camera_id: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
    ) -> int:
        """How many events match. ``since`` is inclusive, ``until`` exclusive."""
        where, args = _filters(type, camera_id, since, until)
        with self._connect() as db:
            row = db.execute(f"SELECT COUNT(*) FROM events{where}", args).fetchone()
        return int(row[0])

    def counts_by(
        self,
        field: str,
        *,
        type: str | None = None,
        camera_id: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
    ) -> dict[str, int]:
        """Event counts grouped by ``type`` or ``camera_id``."""
        if field not in GROUPABLE:
            msg = f"can only group by {sorted(GROUPABLE)}, not {field!r}"
            raise ValueError(msg)
        where, args = _filters(type, camera_id, since, until)
        # `field` is safe to interpolate: it was checked against GROUPABLE above.
        sql = f"SELECT {field}, COUNT(*) FROM events{where} GROUP BY {field} ORDER BY {field}"
        with self._connect() as db:
            return {row[0]: int(row[1]) for row in db.execute(sql, args)}


def _filters(
    type_: str | None,
    camera_id: str | None,
    since: datetime | str | None,
    until: datetime | str | None,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    args: list[object] = []
    if type_ is not None:
        clauses.append("type = ?")
        args.append(type_)
    if camera_id is not None:
        clauses.append("camera_id = ?")
        args.append(camera_id)
    if since is not None:
        clauses.append("timestamp >= ?")
        args.append(_iso(since))
    if until is not None:
        clauses.append("timestamp < ?")
        args.append(_iso(until))
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def _from_row(row: sqlite3.Row) -> StoredEvent:
    box = json.loads(row["box"])
    return StoredEvent(
        event_id=row["event_id"],
        camera_id=row["camera_id"],
        type=row["type"],
        track_id=row["track_id"],
        confidence=row["confidence"],
        timestamp=row["timestamp"],
        started_at=row["started_at"],
        snapshot_path=row["snapshot_path"],
        missing=tuple(json.loads(row["missing"])),
        zone_id=row["zone_id"],
        frame_index=row["frame_index"],
        stream_time_s=row["stream_time_s"],
        box=(box[0], box[1], box[2], box[3]),
    )

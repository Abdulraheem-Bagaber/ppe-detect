"""Delete events and snapshots older than ``storage.retention_days``.

Runs once at startup and then once a day on a background thread. Old
footage of workers is personal data under PDPL: keeping it forever "just in
case" is a liability, not a feature.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ppe.storage.events_db import EventStore

log = logging.getLogger("ppe.storage")

DAY_S = 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class PurgeResult:
    events: int
    files: int


def purge(
    store: EventStore, snapshot_dir: str | Path, retention_days: float, now: datetime | None = None
) -> PurgeResult:
    """Delete everything older than the retention window. Returns what was removed."""
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=retention_days)

    removed_files = 0
    paths = store.delete_older_than(cutoff)
    for path in paths:
        removed_files += _unlink(Path(path))

    # Orphans: snapshots whose row is already gone (e.g. a crash between the
    # row delete and the file delete). Judged by file age.
    root = Path(snapshot_dir)
    if root.is_dir():
        for image in root.rglob("*.jpg"):
            if datetime.fromtimestamp(image.stat().st_mtime, UTC) < cutoff:
                removed_files += _unlink(image)
        # Day folders that are now empty.
        for folder in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
            if not any(folder.iterdir()):
                folder.rmdir()

    if paths or removed_files:
        log.info(
            "retention: removed %d events and %d snapshots older than %s",
            len(paths),
            removed_files,
            cutoff.date(),
        )
    return PurgeResult(events=len(paths), files=removed_files)


def _unlink(path: Path) -> int:
    try:
        path.unlink()
    except FileNotFoundError:
        return 0
    return 1


class RetentionWorker:
    """Purges at start, then every ``interval_s`` (a day), until stopped."""

    def __init__(
        self,
        store: EventStore,
        snapshot_dir: str | Path,
        retention_days: float,
        interval_s: float = DAY_S,
    ) -> None:
        self.store = store
        self.snapshot_dir = snapshot_dir
        self.retention_days = retention_days
        self.interval_s = interval_s
        self.runs = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ppe-retention", daemon=True)

    def start(self) -> RetentionWorker:
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                purge(self.store, self.snapshot_dir, self.retention_days)
            except Exception:
                log.exception("retention purge failed; will try again next interval")
            self.runs += 1
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

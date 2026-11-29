"""Gets stored events to every enabled output, reliably, without blocking cameras.

    storage worker --submit()--> [bounded queue] --> dispatcher thread
                                                        |  fans out
                         +------------------------------+------------------+
                         v                              v                  v
                   webhook worker                  mqtt worker       milestone worker
                   (own schedule)                  (own schedule)    (own schedule)

- ``submit`` never blocks. A full queue drops its oldest event and counts it;
  that event's deliveries are still `pending` in the outbox table, so they
  are picked up again at the next start.
- Each output has its own worker thread and its own retry schedule. A dead
  webhook sleeping through its 8 s backoff cannot delay an MQTT publish, and
  one slow retry does not hold up the next event's first attempt.
- Every attempt is written to the outbox: pending -> sent, or after the
  last retry, failed.
- On start, ``pending`` rows are loaded and retried: a restart loses nothing.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from collections.abc import Sequence

from ppe.config.schema import OutputsConfig
from ppe.core.metrics import Metrics
from ppe.core.queues import DropOldestQueue
from ppe.outputs.base import Output
from ppe.storage.events_db import FAILED, PENDING, SENT, EventStore, StoredEvent

log = logging.getLogger("ppe.outputs")

POLL_S = 0.2
MAX_ERROR_CHARS = 500


class OutputWorker:
    """Delivers to one output, retrying on its own schedule."""

    def __init__(
        self, output: Output, store: EventStore, retry_delays_s: Sequence[float], metrics: Metrics
    ) -> None:
        self.output = output
        self.store = store
        self.delays = list(retry_delays_s)
        self.max_attempts = len(self.delays) + 1
        self.metrics = metrics
        # (due time, tie-breaker, event, attempts already made)
        self._due: list[tuple[float, int, StoredEvent, int]] = []
        self._seq = itertools.count()
        self._wake = threading.Condition()
        self._stop = threading.Event()
        self._busy = False
        self._thread = threading.Thread(
            target=self._run, name=f"ppe-out-{output.name}", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def schedule(self, event: StoredEvent, attempts: int = 0, delay_s: float = 0.0) -> None:
        with self._wake:
            heapq.heappush(
                self._due, (time.monotonic() + delay_s, next(self._seq), event, attempts)
            )
            self._wake.notify()

    @property
    def idle(self) -> bool:
        with self._wake:
            return not self._due and not self._busy

    def _next_due(self) -> tuple[StoredEvent, int] | None:
        with self._wake:
            while not self._stop.is_set():
                if self._due:
                    wait = self._due[0][0] - time.monotonic()
                    if wait <= 0:
                        _, _, event, attempts = heapq.heappop(self._due)
                        self._busy = True
                        return event, attempts
                    self._wake.wait(min(wait, POLL_S))
                else:
                    self._wake.wait(POLL_S)
            return None

    def _run(self) -> None:
        while (item := self._next_due()) is not None:
            event, attempts = item
            try:
                self._attempt(event, attempts + 1)
            finally:
                with self._wake:
                    self._busy = False

    def _attempt(self, event: StoredEvent, attempt: int) -> None:
        name = self.output.name
        try:
            self.output.deliver(event)
        except Exception as exc:  # any failure of one output is contained here
            error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
            if attempt >= self.max_attempts:
                self.store.record_attempt(
                    event.event_id, name, status=FAILED, attempts=attempt, error=error
                )
                self.metrics.inc(f"outputs.{name}.failed")
                log.error(
                    "%s: giving up on %s after %d attempts: %s",
                    name,
                    event.event_id,
                    attempt,
                    error,
                )
                return
            delay = self.delays[attempt - 1]
            self.store.record_attempt(
                event.event_id, name, status=PENDING, attempts=attempt, error=error
            )
            self.metrics.inc(f"outputs.{name}.retries")
            log.warning(
                "%s: attempt %d for %s failed (%s); retry in %.1fs",
                name,
                attempt,
                event.event_id,
                error,
                delay,
            )
            self.schedule(event, attempt, delay)
            return
        self.store.record_attempt(event.event_id, name, status=SENT, attempts=attempt)
        self.metrics.inc(f"outputs.{name}.sent")

    def stop(self) -> None:
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        self._thread.join(timeout=5)
        self.output.close()


class Dispatcher:
    def __init__(
        self,
        store: EventStore,
        outputs: Sequence[Output],
        config: OutputsConfig,
        metrics: Metrics | None = None,
    ) -> None:
        self.store = store
        self.metrics = metrics or Metrics()
        self._queue: DropOldestQueue[StoredEvent] = DropOldestQueue(config.queue_size)
        self.workers = {
            o.name: OutputWorker(o, store, config.retry_delays_s, self.metrics) for o in outputs
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ppe-dispatcher", daemon=True)
        # Accepted into the queue vs. handed on to the workers. Equal (and all
        # workers idle) means nothing is in flight -- see wait_idle.
        self._counts_lock = threading.Lock()
        self._accepted = 0
        self._handed = 0

    @property
    def queue_depth(self) -> int:
        return len(self._queue)

    @property
    def output_names(self) -> list[str]:
        """What the recorder writes outbox rows for."""
        return list(self.workers)

    def start(self) -> Dispatcher:
        for worker in self.workers.values():
            worker.start()
        self._resume_pending()
        self._thread.start()
        return self

    def _resume_pending(self) -> None:
        """Retry deliveries left pending by a previous run."""
        resumed = 0
        for event_id, output, attempts in self.store.pending_deliveries():
            worker = self.workers.get(output)
            event = self.store.get(event_id)
            if worker is None or event is None:
                continue  # output now disabled, or event purged: leave the row
            worker.schedule(event, attempts)
            resumed += 1
        if resumed:
            log.info("outputs: resuming %d pending deliveries from the last run", resumed)
            self.metrics.inc("outputs.resumed", resumed)

    def submit(self, event: StoredEvent) -> None:
        """Never blocks. A full queue drops the oldest (still pending in the outbox)."""
        with self._counts_lock:
            self._accepted += 1
            if not self._queue.put(event):
                self._accepted -= 1  # the dropped one will never be handed on
                self.metrics.inc("outputs.queue.dropped")
                log.warning("output queue full: dropped the oldest event (still pending in outbox)")

    def _run(self) -> None:
        while not self._stop.is_set():
            event = self._queue.get(timeout=POLL_S)
            if event is None:
                continue
            for worker in self.workers.values():
                worker.schedule(event)
            with self._counts_lock:
                self._handed += 1

    def wait_idle(self, timeout: float) -> bool:
        """Block until everything queued has been sent or given up on. For CLI runs and tests."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._counts_lock:
                handed_all = self._handed == self._accepted
            if handed_all and all(w.idle for w in self.workers.values()):
                return True
            time.sleep(0.05)
        return False

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        for worker in self.workers.values():
            worker.stop()

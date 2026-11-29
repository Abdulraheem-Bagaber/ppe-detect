"""Fan stored events and gate decisions out to live listeners (the dashboard's SSE feed).

The storage worker calls :meth:`publish`; each open browser tab has its own
small queue. A tab that stops reading cannot slow anything down: when its
queue is full, its oldest event is dropped (it can refetch from /events).
"""

from __future__ import annotations

import contextlib
import queue
import threading

from ppe.storage.events_db import GateDecision, StoredEvent

Item = StoredEvent | GateDecision

SUBSCRIBER_QUEUE = 100


class EventBroadcaster:
    def __init__(self) -> None:
        self._subscribers: set[queue.Queue[Item]] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue[Item]:
        inbox: queue.Queue[Item] = queue.Queue(maxsize=SUBSCRIBER_QUEUE)
        with self._lock:
            self._subscribers.add(inbox)
        return inbox

    def unsubscribe(self, inbox: queue.Queue[Item]) -> None:
        with self._lock:
            self._subscribers.discard(inbox)

    @property
    def listeners(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish(self, event: Item) -> None:
        with self._lock:
            inboxes = list(self._subscribers)
        for inbox in inboxes:
            while True:
                try:
                    inbox.put_nowait(event)
                    break
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        inbox.get_nowait()  # drop that tab's oldest
